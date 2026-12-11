#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(rustdoc::private_intra_doc_links)]
#![deny(rustdoc::bare_urls)]
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Ergonomic procedural macros (`#[tool_fn]` and `tool!`) for `rmcp-router`.

use darling::{FromMeta, ast::NestedMeta};
use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::{ToTokens, format_ident, quote};
use syn::{
    Attribute, Expr, FnArg, ItemFn, Path, ReturnType, Signature, Token, Type, parse_macro_input,
    punctuated::Punctuated,
};

#[derive(FromMeta, Default, Debug)]
#[darling(default)]
struct ToolFnAttribute {
    name: Option<String>,
    title: Option<String>,
    description: Option<darling::util::PreservedStrExpr>,
    input_schema: Option<Expr>,
    output: Option<Expr>,
    output_schema: Option<Expr>,
    annotations: Option<ToolAnnotationsAttribute>,
    icons: Option<Expr>,
    meta: Option<Expr>,
    exposure: Option<darling::util::PreservedStrExpr>,
    search_keywords: Option<Expr>,
    #[allow(dead_code)]
    local: bool,
}

#[derive(FromMeta, Default, Debug)]
#[darling(default)]
struct ToolAnnotationsAttribute {
    title: Option<String>,
    read_only_hint: Option<bool>,
    destructive_hint: Option<bool>,
    idempotent_hint: Option<bool>,
    open_world_hint: Option<bool>,
}

/// Marks a standalone `fn` or `async fn` as an MCP tool handler and generates companion
/// `<fn_name>_tool_spec()` and `<fn_name>_tool_handler` items used by [`tool!`].
///
/// The original function is left completely untouched so it can be unit-tested directly
/// with `&MyState` (zero-clone borrowed state) and registered on an `McpRouter` via
/// `tool!(my_fn)`.
///
/// Both `async fn(state: &MyState, ...)` and `fn(state: &MyState, ...)` borrow state
/// directly from `ToolCallContext::service` without requiring `MyState: Clone`.
#[proc_macro_attribute]
pub fn tool_fn(attr: TokenStream, input: TokenStream) -> TokenStream {
    let attr_ts: TokenStream2 = attr.into();
    let input_ts: TokenStream2 = input.into();
    expand_tool_fn(attr_ts, input_ts).unwrap_or_else(|err| err.to_compile_error()).into()
}

/// Expands `tool!(path::to::handler_fn)` into
/// `(path::to::handler_fn_tool_spec(), path::to::handler_fn_tool_handler)`.
///
/// Pairs seamlessly with [`macro@tool_fn`] and `McpRouter::tool` / `McpRouter::route`.
#[proc_macro]
pub fn tool(input: TokenStream) -> TokenStream {
    let path = parse_macro_input!(input as Path);
    let mut spec_path = path.clone();
    let mut handler_path = path.clone();
    let Some(spec_last) = spec_path.segments.last_mut() else {
        return syn::Error::new_spanned(path, "expected a function path").to_compile_error().into();
    };
    let Some(handler_last) = handler_path.segments.last_mut() else {
        return syn::Error::new_spanned(path, "expected a function path").to_compile_error().into();
    };
    spec_last.ident = format_ident!("{}_tool_spec", spec_last.ident);
    handler_last.ident = format_ident!("{}_tool_handler", handler_last.ident);
    quote! { (#spec_path(), #handler_path) }.into()
}

/// Expands `tools![fn_a, mod_b::fn_b, ...]` into a heterogeneous `Vec` of normalized routes
/// ready to pass into `McpRouter::tools` / `McpRouter::try_tools`.
///
/// Each function's tool name is taken from its `#[tool_fn]` metadata (defaulting to the
/// function name, or overridden via `#[tool_fn(name = "...")]`).
#[proc_macro]
pub fn tools(input: TokenStream) -> TokenStream {
    let paths = parse_macro_input!(input with Punctuated::<Path, Token![,]>::parse_terminated);
    if paths.is_empty() {
        return quote! {
            ::std::vec::Vec::<::rmcp_router::RouterRoute<_>>::new()
        }
        .into();
    }

    let mut entries = Vec::with_capacity(paths.len());
    for path in paths {
        let mut spec_path = path.clone();
        let mut handler_path = path.clone();
        let Some(spec_last) = spec_path.segments.last_mut() else {
            return syn::Error::new_spanned(path, "expected a function path")
                .to_compile_error()
                .into();
        };
        let Some(handler_last) = handler_path.segments.last_mut() else {
            return syn::Error::new_spanned(path, "expected a function path")
                .to_compile_error()
                .into();
        };
        spec_last.ident = format_ident!("{}_tool_spec", spec_last.ident);
        handler_last.ident = format_ident!("{}_tool_handler", handler_last.ident);
        entries.push(quote! {
            ::rmcp_router::IntoRouterRoute::into_router_route((#spec_path(), #handler_path))
        });
    }

    quote! { ::std::vec![#(#entries),*] }.into()
}

fn expand_tool_fn(attr: TokenStream2, input: TokenStream2) -> syn::Result<TokenStream2> {
    let attribute = if attr.is_empty() {
        ToolFnAttribute::default()
    } else {
        let attr_args = NestedMeta::parse_meta_list(attr)?;
        ToolFnAttribute::from_list(&attr_args)?
    };

    let fn_item = syn::parse2::<ItemFn>(input)?;
    let fn_ident = &fn_item.sig.ident;
    let vis = &fn_item.vis;
    let spec_fn_ident = format_ident!("{fn_ident}_tool_spec");
    let handler_fn_ident = format_ident!("{fn_ident}_tool_handler");

    let handler_wrapper = build_handler_wrapper(&fn_item, &handler_fn_ident)?;

    let name = attribute.name.unwrap_or_else(|| fn_ident.to_string());

    let description_expr = match attribute.description {
        Some(desc) => Some(Expr::from(desc)),
        None => fn_item.attrs.iter().try_fold(None, extract_doc_line)?,
    };
    let description_tokens = match description_expr {
        Some(expr) => quote! { Some(#expr.into()) },
        None => quote! { None },
    };

    let input_schema_expr = if let Some(schema) = attribute.input_schema {
        schema
    } else if let Some(params_ty) = find_parameters_type_in_sig(&fn_item.sig) {
        syn::parse2::<Expr>(quote! {
            ::rmcp::handler::server::common::schema_for_input::<#params_ty>()
                .unwrap_or_else(|e| {
                    panic!(
                        "Invalid input schema for `{}`: {e}",
                        ::std::any::type_name::<#params_ty>()
                    )
                })
        })?
    } else {
        syn::parse2::<Expr>(quote! {
            ::rmcp::handler::server::common::schema_for_empty_input()
        })?
    };

    if attribute.output.is_some() && attribute.output_schema.is_some() {
        return Err(syn::Error::new_spanned(
            &fn_item.sig.ident,
            "cannot specify both `output` and `output_schema` in #[tool_fn]",
        ));
    }

    let explicit_output_schema = match attribute.output {
        Some(expr) => {
            let output_ty = parse_output_type(expr)?;
            Some(syn::parse2::<Expr>(quote! {
                ::rmcp::handler::server::tool::schema_for_output::<#output_ty>()
            })?)
        }
        None => attribute.output_schema,
    };

    let output_schema_expr = explicit_output_schema.or_else(|| match &fn_item.sig.output {
        ReturnType::Type(_, ret_ty) => extract_schema_from_return_type(ret_ty),
        ReturnType::Default => None,
    });

    let title_call = attribute.title.map(|t| quote! { .with_title(#t) }).unwrap_or_default();
    let output_schema_call =
        output_schema_expr.map(|s| quote! { .with_raw_output_schema(#s) }).unwrap_or_default();
    let annotations_call = attribute
        .annotations
        .map(|ann| {
            let title = wrap_option(ann.title);
            let read_only = wrap_option(ann.read_only_hint);
            let destructive = wrap_option(ann.destructive_hint);
            let idempotent = wrap_option(ann.idempotent_hint);
            let open_world = wrap_option(ann.open_world_hint);
            quote! {
                .with_annotations(::rmcp::model::ToolAnnotations::from_raw(
                    #title,
                    #read_only,
                    #destructive,
                    #idempotent,
                    #open_world,
                ))
            }
        })
        .unwrap_or_default();
    let icons_call = attribute.icons.map(|i| quote! { .with_icons(#i) }).unwrap_or_default();
    let meta_call = attribute.meta.map(|m| quote! { .with_meta(#m) }).unwrap_or_default();

    let exposure_call = match attribute.exposure {
        Some(expr) => {
            let resolved = resolve_exposure_expr(Expr::from(expr))?;
            quote! { .with_exposure(#resolved) }
        }
        None => TokenStream2::new(),
    };

    let search_keywords_call = attribute
        .search_keywords
        .map(|kw| quote! { .with_search_keywords(#kw) })
        .unwrap_or_default();

    Ok(quote! {
        #[doc(hidden)]
        #vis fn #spec_fn_ident() -> ::rmcp_router::ToolSpec {
            let tool = ::rmcp::model::Tool::new_with_raw(
                #name,
                #description_tokens,
                #input_schema_expr,
            )
            #title_call
            #output_schema_call
            #annotations_call
            #icons_call
            #meta_call;
            ::rmcp_router::ToolSpec::new(tool)#exposure_call #search_keywords_call
        }

        #handler_wrapper

        #fn_item
    })
}

fn build_handler_wrapper(
    fn_item: &ItemFn,
    handler_fn_ident: &syn::Ident,
) -> syn::Result<TokenStream2> {
    let vis = &fn_item.vis;
    let fn_ident = &fn_item.sig.ident;
    let is_async = fn_item.sig.asyncness.is_some();

    let mut typed_inputs: Vec<&syn::PatType> = Vec::with_capacity(fn_item.sig.inputs.len());
    for input in &fn_item.sig.inputs {
        match input {
            FnArg::Receiver(recv) => {
                return Err(syn::Error::new_spanned(
                    recv,
                    "#[tool_fn] is for standalone functions; take `state: &MyState` instead of `&self`",
                ));
            }
            FnArg::Typed(pat_type) => typed_inputs.push(pat_type),
        }
    }

    let ret_ty: TokenStream2 = match &fn_item.sig.output {
        ReturnType::Default => quote! { () },
        ReturnType::Type(_, ty) => quote! { #ty },
    };

    // Detect leading `&State` (shared reference) vs `&mut State` (unsupported).
    let borrowed_state_ty: Option<&Type> = if let Some(first) = typed_inputs.first() {
        if let Type::Reference(type_ref) = &*first.ty {
            if type_ref.mutability.is_some() {
                return Err(syn::Error::new_spanned(
                    first,
                    "borrowed state in #[tool_fn] must be a shared reference `&S`; \
                     use interior mutability (such as Mutex or RwLock) for mutation",
                ));
            }
            Some(&*type_ref.elem)
        } else {
            None
        }
    } else {
        None
    };

    if is_async && let Some(state_ty) = borrowed_state_ty {
        let rest_idents: Vec<syn::Ident> =
            (1..typed_inputs.len()).map(|idx| format_ident!("__rmcp_arg_{idx}")).collect();
        let rest_tys: Vec<&Type> = typed_inputs[1..].iter().map(|pt| &*pt.ty).collect();

        return Ok(quote! {
            #[doc(hidden)]
            #vis fn #handler_fn_ident(
                __rmcp_state: &#state_ty,
                #(#rest_idents: #rest_tys,)*
            ) -> ::rmcp_router::BoxFuture<'_, #ret_ty> {
                ::std::boxed::Box::pin(#fn_ident(__rmcp_state, #(#rest_idents,)*))
            }
        });
    }

    let arg_idents: Vec<syn::Ident> =
        (0..typed_inputs.len()).map(|idx| format_ident!("__rmcp_arg_{idx}")).collect();
    let arg_tys: Vec<&Type> = typed_inputs.iter().map(|pt| &*pt.ty).collect();

    if is_async {
        Ok(quote! {
            #[doc(hidden)]
            #vis async fn #handler_fn_ident(
                #(#arg_idents: #arg_tys,)*
            ) -> #ret_ty {
                #fn_ident(#(#arg_idents,)*).await
            }
        })
    } else {
        Ok(quote! {
            #[doc(hidden)]
            #vis fn #handler_fn_ident(
                #(#arg_idents: #arg_tys,)*
            ) -> #ret_ty {
                #fn_ident(#(#arg_idents,)*)
            }
        })
    }
}

fn resolve_exposure_expr(expr: Expr) -> syn::Result<TokenStream2> {
    if let Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(lit_str), .. }) = &expr {
        let preset = match lit_str.value().as_str() {
            "direct" => quote! { ::rmcp_router::Exposure::DIRECT },
            "code_mode_only" | "code_mode" => quote! { ::rmcp_router::Exposure::CODE_MODE_ONLY },
            "all" => quote! { ::rmcp_router::Exposure::ALL },
            "internal_code_only" => quote! { ::rmcp_router::Exposure::INTERNAL_CODE_ONLY },
            "hidden" => quote! { ::rmcp_router::Exposure::HIDDEN },
            other => {
                return Err(syn::Error::new_spanned(
                    lit_str,
                    format!(
                        "unknown exposure preset `{other}`; expected one of: \
                         \"direct\", \"code_mode_only\", \"all\", \"internal_code_only\", \"hidden\", \
                         or an `Exposure` expression"
                    ),
                ));
            }
        };
        return Ok(preset);
    }
    Ok(quote! { #expr })
}

fn wrap_option<T: ToTokens>(val: Option<T>) -> TokenStream2 {
    val.map(|v| quote! { Some(#v.into()) }).unwrap_or_else(|| quote! { None })
}

fn extract_doc_line(existing_docs: Option<Expr>, attr: &Attribute) -> syn::Result<Option<Expr>> {
    if !attr.path().is_ident("doc") {
        return Ok(existing_docs);
    }

    let syn::Meta::NameValue(name_value) = &attr.meta else {
        return Ok(existing_docs);
    };

    let value = &name_value.value;
    let this_expr: Option<Expr> = match value {
        Expr::Macro(_) => Some(value.clone()),
        Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(lit_str), .. }) => {
            let content = lit_str.value().trim().to_string();
            if content.is_empty() {
                return Ok(existing_docs);
            }
            Some(Expr::Lit(syn::ExprLit {
                attrs: Vec::new(),
                lit: syn::Lit::Str(syn::LitStr::new(&content, lit_str.span())),
            }))
        }
        _ => return Ok(existing_docs),
    };

    match (existing_docs, this_expr) {
        (Some(existing), Some(this)) => {
            syn::parse2::<Expr>(quote! { concat!(#existing, "\n", #this) }).map(Some)
        }
        (Some(existing), None) => Ok(Some(existing)),
        (None, Some(this)) => Ok(Some(this)),
        (None, None) => Ok(None),
    }
}

fn find_parameters_type_in_sig(sig: &Signature) -> Option<Box<Type>> {
    sig.inputs.iter().find_map(|input| {
        if let FnArg::Typed(pat_type) = input
            && let Type::Path(type_path) = &*pat_type.ty
            && type_path.path.segments.last().is_some_and(|seg| seg.ident == "Parameters")
        {
            return Some(pat_type.ty.clone());
        }
        None
    })
}

fn extract_json_inner_type(ty: &Type) -> Option<&Type> {
    if let Type::Path(type_path) = ty
        && let Some(last_segment) = type_path.path.segments.last()
        && last_segment.ident == "Json"
        && let syn::PathArguments::AngleBracketed(args) = &last_segment.arguments
        && let Some(syn::GenericArgument::Type(inner_type)) = args.args.first()
    {
        return Some(inner_type);
    }
    None
}

fn extract_schema_from_return_type(ret_type: &Type) -> Option<Expr> {
    if let Some(inner_type) = extract_json_inner_type(ret_type) {
        return syn::parse2::<Expr>(quote! {
            ::rmcp::handler::server::tool::schema_for_output::<#inner_type>()
        })
        .ok();
    }

    let Type::Path(type_path) = ret_type else {
        return None;
    };
    let last_segment = type_path.path.segments.last()?;
    if last_segment.ident != "Result" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last_segment.arguments else {
        return None;
    };
    let syn::GenericArgument::Type(ok_type) = args.args.first()? else {
        return None;
    };
    let inner_type = extract_json_inner_type(ok_type)?;

    syn::parse2::<Expr>(quote! {
        ::rmcp::handler::server::tool::schema_for_output::<#inner_type>()
    })
    .ok()
}

fn parse_output_type(expr: Expr) -> syn::Result<Type> {
    if let Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(lit_str), .. }) = &expr {
        return syn::parse_str::<Type>(&lit_str.value())
            .map_err(|e| syn::Error::new_spanned(lit_str, format!("invalid output type: {e}")));
    }
    let tokens = expr.to_token_stream();
    syn::parse2::<Type>(tokens)
        .map_err(|e| syn::Error::new_spanned(expr, format!("invalid output type: {e}")))
}
