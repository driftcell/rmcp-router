#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(rustdoc::private_intra_doc_links)]
#![deny(rustdoc::bare_urls)]
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Procedural macros for defining and registering MCP tool handlers in `rmcp-router`.
//!
//! Most users should depend on `rmcp-router` directly rather than this crate: `rmcp-router`
//! re-exports [`macro@tool_fn`], [`tool!`], and [`tools!`] under its default `macros` feature.
//!
//! # Provided macros
//!
//! - [`macro@tool_fn`]: annotates a standalone `fn` or `async fn` as an MCP tool handler while
//!   leaving the original function untouched for direct unit testing.
//! - [`tool!`]: expands a `#[tool_fn]` path into a `(ToolSpec, handler)` pair for
//!   `McpRouter::tool` or `McpRouter::route`.
//! - [`tools!`]: expands a comma-separated list of `#[tool_fn]` paths into a heterogeneous
//!   `Vec<RouterRoute<_>>` for `McpRouter::tools` or `McpRouter::try_tools`.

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

/// Marks a standalone `fn` or `async fn` as an MCP tool handler.
///
/// The macro emits two `#[doc(hidden)]` companion items with the same visibility as the
/// annotated function — `<fn_name>_tool_spec()` and `<fn_name>_tool_handler` — while leaving
/// the original function completely untouched so you can call it directly in unit tests.
/// Register the tool on an `McpRouter` with [`tool!`] or [`tools!`].
///
/// # Function signatures & borrowed state
///
/// - Must be a standalone `fn` or `async fn`. Methods taking `self`, `&self`, or `&mut self`
///   are rejected at compile time.
/// - **Zero-clone borrowed state**: if the first parameter is a shared reference `state: &S`,
///   the generated handler borrows `&S` directly from `ToolCallContext::service` without
///   requiring `S: Clone`. Mutable references (`&mut S`) are rejected at compile time; use
///   interior mutability (such as `Mutex`, `RwLock`, or atomics) instead.
/// - **Input schema inference**: if any parameter has type `Parameters<T>`, the input JSON
///   Schema is generated via `rmcp::handler::server::common::schema_for_input::<Parameters<T>>()`.
///   Otherwise, an empty object schema is used unless `input_schema = ...` is provided.
/// - **Output schema inference**: if neither `output` nor `output_schema` is set and the return
///   type is `Json<T>` or `Result<Json<T>, E>`, the output JSON Schema is generated via
///   `rmcp::handler::server::tool::schema_for_output::<T>()`.
/// - **Schema caching**: for non-generic functions whose input/output schemas are type-derived,
///   each generated `Arc<JsonObject>` is cached once in a process-wide `OnceLock`.
/// - **Description extraction**: when `description = ...` is omitted, `///` doc comments (and
///   macro doc attributes such as `#[doc = include_str!("...")]`) become the tool's MCP
///   description, preserving intentional indentation and internal blank lines.
///
/// # Attributes
///
/// All arguments to `#[tool_fn(...)]` are optional:
///
/// | Attribute | Form | Description |
/// | --- | --- | --- |
/// | `name` | `name = "create"` | MCP tool name (defaults to the function name; supports dotted segments like `"pr.create"`). |
/// | `title` | `title = "Create PR"` | Human-readable display title (`Tool::title`). |
/// | `description` | `description = "..."` or expr | Overrides doc-comment extraction for `Tool::description`. |
/// | `input_schema` | `input_schema = expr` | Custom `Arc<JsonObject>` overriding `Parameters<T>` schema inference. |
/// | `output` | `output = MyOut` or `"path::MyOut"` | Shorthand for `schema_for_output::<MyOut>()`. Mutually exclusive with `output_schema`. |
/// | `output_schema` | `output_schema = expr` | Custom `Arc<JsonObject>` output schema. Mutually exclusive with `output`. |
/// | `annotations` | `annotations(read_only_hint = true, ...)` | Sets `ToolAnnotations` (`title`, `read_only_hint`, `destructive_hint`, `idempotent_hint`, `open_world_hint`). |
/// | `icons` | `icons = expr` | Sets `Tool::icons`. |
/// | `meta` | `meta = expr` | Sets MCP wire `Tool::meta`. |
/// | `exposure` | `exposure = "direct"` or `Exposure` expr | Per-tool visibility override. String presets: `"direct"`, `"code_mode_only"` (alias `"code_mode"`), `"all"`, `"internal_code_only"`, `"hidden"`. Defaults to inheriting from parent router groups. |
/// | `search_keywords` | `search_keywords = ["pr", "merge"]` | Search-only keywords/aliases indexed by Code Mode without polluting MCP wire `Tool::description` or `_meta`. |
///
/// # Examples
///
/// Basic stateless tool with `Parameters<T>` and doc-comment description:
///
/// ```rust,ignore
/// use rmcp::handler::server::wrapper::Parameters;
/// use rmcp_router::{McpRouter, tool, tool_fn};
/// use schemars::JsonSchema;
/// use serde::Deserialize;
///
/// #[derive(Deserialize, JsonSchema)]
/// struct GreetInput {
///     /// Name of the person to greet.
///     name: String,
/// }
///
/// /// Greet a user by name.
/// #[tool_fn(annotations(read_only_hint = true, idempotent_hint = true))]
/// async fn greet(Parameters(input): Parameters<GreetInput>) -> String {
///     format!("Hello, {}!", input.name)
/// }
///
/// let router = McpRouter::new().tool(tool!(greet));
/// ```
///
/// Stateful tool borrowing `&AppState` (no `Clone` required), with structured JSON output,
/// exposure policy, and search-only keywords:
///
/// ```rust,ignore
/// use rmcp::handler::server::wrapper::{Json, Parameters};
/// use rmcp_router::{McpRouter, tool, tool_fn};
/// use schemars::JsonSchema;
/// use serde::{Deserialize, Serialize};
///
/// struct AppState {
///     org: String,
/// }
///
/// #[derive(Deserialize, JsonSchema)]
/// struct CreateIssueInput {
///     title: String,
/// }
///
/// #[derive(Serialize, JsonSchema)]
/// struct IssueOutput {
///     url: String,
/// }
///
/// /// Create a new issue in the configured organization.
/// #[tool_fn(
///     name = "create",
///     title = "Create Issue",
///     annotations(read_only_hint = false, destructive_hint = false),
///     exposure = "code_mode_only",
///     search_keywords = ["bug", "ticket", "issue tracker"],
/// )]
/// async fn create_issue(
///     state: &AppState,
///     Parameters(input): Parameters<CreateIssueInput>,
/// ) -> Json<IssueOutput> {
///     Json(IssueOutput {
///         url: format!("https://example.com/{}/issues?title={}", state.org, input.title),
///     })
/// }
///
/// let router = McpRouter::new()
///     .nest("issues", McpRouter::new().tool(tool!(create_issue)))
///     .with_state(AppState { org: "driftcell".into() });
/// ```
#[proc_macro_attribute]
pub fn tool_fn(attr: TokenStream, input: TokenStream) -> TokenStream {
    let attr_ts: TokenStream2 = attr.into();
    let input_ts: TokenStream2 = input.into();
    expand_tool_fn(attr_ts, input_ts).unwrap_or_else(|err| err.to_compile_error()).into()
}

/// Expands a [`macro@tool_fn`] function path into a `(ToolSpec, handler)` pair for
/// `McpRouter::tool` or `McpRouter::route`.
///
/// Specifically, `tool!(path::to::handler_fn)` expands to:
///
/// ```text
/// (path::to::handler_fn_tool_spec(), path::to::handler_fn_tool_handler)
/// ```
///
/// Use `McpRouter::tool(tool!(my_fn))` to register under the tool's declared name (function
/// name or `#[tool_fn(name = "...")]`), or `McpRouter::route("alias", tool!(my_fn))` to
/// override the route path.
///
/// Because `#[tool_fn]` emits `<fn_name>_tool_spec` and `<fn_name>_tool_handler` in the
/// defining module, reference handlers through their defining module path (or glob-reexport
/// with `pub use module::*;`) rather than single-item `pub use module::handler_fn;`.
///
/// # Examples
///
/// ```rust,ignore
/// use rmcp_router::{McpRouter, tool, tool_fn};
///
/// #[tool_fn]
/// async fn ping() -> String {
///     "pong".into()
/// }
///
/// let router = McpRouter::new()
///     .tool(tool!(ping))
///     .route("health.check", tool!(ping));
/// ```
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

/// Expands a comma-separated list of [`macro@tool_fn`] paths into a `Vec<RouterRoute<_>>`
/// ready for `McpRouter::tools` or `McpRouter::try_tools`.
///
/// Each handler is normalized via `IntoRouterRoute::into_router_route`, allowing functions
/// with different parameter extractors and return types to be registered in a single slice
/// without manual boxing. Each tool's route name comes from its `#[tool_fn]` metadata
/// (defaulting to the function name, or overridden via `#[tool_fn(name = "...")]`).
///
/// Passing an empty list (`tools![]`) produces an empty `Vec<RouterRoute<_>>`.
///
/// # Examples
///
/// ```rust,ignore
/// use rmcp_router::{McpRouter, tool_fn, tools};
///
/// #[tool_fn]
/// async fn list() -> String {
///     "[]".into()
/// }
///
/// #[tool_fn(name = "get")]
/// async fn get_item() -> String {
///     "{}".into()
/// }
///
/// let router = McpRouter::new()
///     .summary("Item operations")
///     .tools(tools![list, get_item]);
/// ```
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
        None => extract_doc_description(&fn_item.attrs)?,
    };
    let description_tokens = match description_expr {
        Some(expr) => quote! { Some(#expr.into()) },
        None => quote! { None },
    };

    let has_custom_input_schema = attribute.input_schema.is_some();
    let has_custom_output_schema = attribute.output_schema.is_some();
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

    let spec_generics = non_lifetime_generics(&fn_item.sig.generics);
    let (spec_impl_generics, _, spec_where_clause) = spec_generics.split_for_impl();

    // For non-generic tool functions whose schemas are purely type-derived, cache the generated
    // `Arc<JsonObject>` in a process-wide `OnceLock` so repeated router builds share one schema.
    let cached_input_schema_tokens = if spec_generics.params.is_empty() && !has_custom_input_schema
    {
        quote! {
            {
                static __RMCP_INPUT_SCHEMA: ::std::sync::OnceLock<
                    ::std::sync::Arc<::rmcp::model::JsonObject>,
                > = ::std::sync::OnceLock::new();
                ::std::sync::Arc::clone(__RMCP_INPUT_SCHEMA.get_or_init(|| #input_schema_expr))
            }
        }
    } else {
        quote! { #input_schema_expr }
    };

    let output_schema_call = match output_schema_expr {
        Some(s) if spec_generics.params.is_empty() && !has_custom_output_schema => {
            quote! {
                .with_raw_output_schema({
                    static __RMCP_OUTPUT_SCHEMA: ::std::sync::OnceLock<
                        ::std::sync::Arc<::rmcp::model::JsonObject>,
                    > = ::std::sync::OnceLock::new();
                    ::std::sync::Arc::clone(__RMCP_OUTPUT_SCHEMA.get_or_init(|| #s))
                })
            }
        }
        Some(s) => quote! { .with_raw_output_schema(#s) },
        None => TokenStream2::new(),
    };

    Ok(quote! {
        #[doc(hidden)]
        #vis fn #spec_fn_ident #spec_impl_generics () -> ::rmcp_router::ToolSpec #spec_where_clause {
            let tool = ::rmcp::model::Tool::new_with_raw(
                #name,
                #description_tokens,
                #cached_input_schema_tokens,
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

    let (impl_generics, _, where_clause) = fn_item.sig.generics.split_for_impl();

    // Detect leading `&State` (shared reference) vs `&mut State` (unsupported).
    let borrowed_state_ref: Option<&syn::TypeReference> = if let Some(first) = typed_inputs.first()
    {
        if let Type::Reference(type_ref) = &*first.ty {
            if type_ref.mutability.is_some() {
                return Err(syn::Error::new_spanned(
                    first,
                    "borrowed state in #[tool_fn] must be a shared reference `&S`; \
                     use interior mutability (such as Mutex or RwLock) for mutation",
                ));
            }
            Some(type_ref)
        } else {
            None
        }
    } else {
        None
    };

    if is_async && let Some(state_ref) = borrowed_state_ref {
        let state_ty = &*state_ref.elem;
        let rest_idents: Vec<syn::Ident> =
            (1..typed_inputs.len()).map(|idx| format_ident!("__rmcp_arg_{idx}")).collect();
        let rest_tys: Vec<&Type> = typed_inputs[1..].iter().map(|pt| &*pt.ty).collect();
        let declared_lifetimes: std::collections::HashSet<String> = fn_item
            .sig
            .generics
            .params
            .iter()
            .filter_map(|param| match param {
                syn::GenericParam::Lifetime(lt) => Some(lt.lifetime.ident.to_string()),
                _ => None,
            })
            .collect();
        let referenced_types = quote! { (#state_ty, #(#rest_tys),*) -> #ret_ty };
        let retained_lifetimes: std::collections::HashSet<String> = declared_lifetimes
            .iter()
            .filter(|name| {
                tokens_mention_any_lifetime(
                    referenced_types.clone(),
                    &std::collections::HashSet::from([(*name).clone()]),
                )
            })
            .cloned()
            .collect();
        let mut state_lifetime =
            syn::Lifetime::new("'__rmcp_state", proc_macro2::Span::call_site());
        while declared_lifetimes.contains(&state_lifetime.ident.to_string()) {
            state_lifetime = syn::Lifetime::new(
                &format!("'{}_", state_lifetime.ident),
                proc_macro2::Span::call_site(),
            );
        }

        let mut handler_generics =
            late_bound_handler_generics(&fn_item.sig.generics, &retained_lifetimes);
        handler_generics.params.insert(
            0,
            syn::GenericParam::Lifetime(syn::LifetimeParam::new(state_lifetime.clone())),
        );
        let (handler_impl_generics, _, handler_where_clause) = handler_generics.split_for_impl();

        return Ok(quote! {
            #[doc(hidden)]
            #vis fn #handler_fn_ident #handler_impl_generics (
                __rmcp_state: &#state_lifetime #state_ty,
                #(#rest_idents: #rest_tys,)*
            ) -> ::rmcp_router::BoxFuture<#state_lifetime, #ret_ty> #handler_where_clause {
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
            #vis async fn #handler_fn_ident #impl_generics (
                #(#arg_idents: #arg_tys,)*
            ) -> #ret_ty #where_clause {
                #fn_ident(#(#arg_idents,)*).await
            }
        })
    } else {
        Ok(quote! {
            #[doc(hidden)]
            #vis fn #handler_fn_ident #impl_generics (
                #(#arg_idents: #arg_tys,)*
            ) -> #ret_ty #where_clause {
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

fn non_lifetime_generics(generics: &syn::Generics) -> syn::Generics {
    let stripped_lifetimes: std::collections::HashSet<String> = generics
        .params
        .iter()
        .filter_map(|p| match p {
            syn::GenericParam::Lifetime(lt) => Some(lt.lifetime.ident.to_string()),
            _ => None,
        })
        .collect();

    let mut out = syn::Generics::default();
    for param in &generics.params {
        match param {
            syn::GenericParam::Lifetime(_) => {}
            syn::GenericParam::Type(tp) => {
                let mut cloned = tp.clone();
                if !stripped_lifetimes.is_empty() {
                    cloned.bounds = cloned
                        .bounds
                        .into_iter()
                        .filter(|bound| match bound {
                            syn::TypeParamBound::Lifetime(lt) => {
                                !stripped_lifetimes.contains(&lt.ident.to_string())
                            }
                            other => !tokens_mention_any_lifetime(
                                other.to_token_stream(),
                                &stripped_lifetimes,
                            ),
                        })
                        .collect();
                }
                out.params.push(syn::GenericParam::Type(cloned));
            }
            syn::GenericParam::Const(cp) => out.params.push(syn::GenericParam::Const(cp.clone())),
        }
    }
    if let Some(wc) = &generics.where_clause {
        let mut new_wc =
            syn::WhereClause { where_token: wc.where_token, predicates: Punctuated::new() };
        for pred in &wc.predicates {
            match pred {
                syn::WherePredicate::Lifetime(_) => {}
                syn::WherePredicate::Type(pt) => {
                    let mut cloned = pt.clone();
                    if !stripped_lifetimes.is_empty() {
                        // Drop predicates whose bounded type or bounds mention a stripped lifetime.
                        if tokens_mention_any_lifetime(
                            cloned.bounded_ty.to_token_stream(),
                            &stripped_lifetimes,
                        ) {
                            continue;
                        }
                        cloned.bounds = cloned
                            .bounds
                            .into_iter()
                            .filter(|bound| match bound {
                                syn::TypeParamBound::Lifetime(lt) => {
                                    !stripped_lifetimes.contains(&lt.ident.to_string())
                                }
                                other => !tokens_mention_any_lifetime(
                                    other.to_token_stream(),
                                    &stripped_lifetimes,
                                ),
                            })
                            .collect();
                        if cloned.bounds.is_empty() {
                            continue;
                        }
                    }
                    new_wc.predicates.push(syn::WherePredicate::Type(cloned));
                }
                other => new_wc.predicates.push(other.clone()),
            }
        }
        if !new_wc.predicates.is_empty() {
            out.where_clause = Some(new_wc);
        }
    }
    out
}

fn tokens_mention_any_lifetime(
    tokens: proc_macro2::TokenStream,
    lifetimes: &std::collections::HashSet<String>,
) -> bool {
    let mut iter = tokens.into_iter().peekable();
    while let Some(tt) = iter.next() {
        match tt {
            proc_macro2::TokenTree::Punct(p) if p.as_char() == '\'' => {
                if let Some(proc_macro2::TokenTree::Ident(ident)) = iter.peek()
                    && lifetimes.contains(&ident.to_string())
                {
                    return true;
                }
            }
            proc_macro2::TokenTree::Group(group)
                if tokens_mention_any_lifetime(group.stream(), lifetimes) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn late_bound_handler_generics(
    generics: &syn::Generics,
    retained_lifetimes: &std::collections::HashSet<String>,
) -> syn::Generics {
    let lifetime_params: Vec<syn::LifetimeParam> = generics
        .params
        .iter()
        .filter_map(|param| match param {
            syn::GenericParam::Lifetime(param) => Some(param.clone()),
            _ => None,
        })
        .collect();
    if lifetime_params.is_empty() {
        return generics.clone();
    }
    let stripped_params: Vec<syn::LifetimeParam> = lifetime_params
        .iter()
        .filter(|param| !retained_lifetimes.contains(&param.lifetime.ident.to_string()))
        .cloned()
        .collect();
    let stripped_lifetimes: std::collections::HashSet<String> =
        stripped_params.iter().map(|param| param.lifetime.ident.to_string()).collect();

    fn higher_ranked_lifetimes(params: &[syn::LifetimeParam]) -> syn::BoundLifetimes {
        let lifetimes = params
            .iter()
            .cloned()
            .map(|mut param| {
                param.colon_token = None;
                param.bounds = Punctuated::new();
                syn::GenericParam::Lifetime(param)
            })
            .collect();
        syn::BoundLifetimes {
            for_token: Default::default(),
            lt_token: Default::default(),
            lifetimes,
            gt_token: Default::default(),
        }
    }

    fn extend_higher_ranked_lifetimes(
        existing: &mut Option<syn::BoundLifetimes>,
        params: &[syn::LifetimeParam],
    ) {
        let additional = higher_ranked_lifetimes(params);
        let Some(existing) = existing else {
            *existing = Some(additional);
            return;
        };
        let bound_names: std::collections::HashSet<String> = existing
            .lifetimes
            .iter()
            .filter_map(|param| match param {
                syn::GenericParam::Lifetime(param) => Some(param.lifetime.ident.to_string()),
                _ => None,
            })
            .collect();
        for param in additional.lifetimes {
            let name = match &param {
                syn::GenericParam::Lifetime(param) => param.lifetime.ident.to_string(),
                _ => continue,
            };
            if !bound_names.contains(&name) {
                existing.lifetimes.push(param);
            }
        }
    }

    fn mentions_lifetime(
        tokens: &dyn ToTokens,
        lifetimes: &std::collections::HashSet<String>,
    ) -> bool {
        tokens_mention_any_lifetime(tokens.to_token_stream(), lifetimes)
    }

    fn late_bound_param_bound(
        bound: syn::TypeParamBound,
        lifetime_params: &[syn::LifetimeParam],
        stripped_lifetimes: &std::collections::HashSet<String>,
    ) -> Option<syn::TypeParamBound> {
        match bound {
            syn::TypeParamBound::Lifetime(lifetime)
                if stripped_lifetimes.contains(&lifetime.ident.to_string()) =>
            {
                None
            }
            syn::TypeParamBound::Trait(mut trait_bound)
                if mentions_lifetime(&trait_bound, stripped_lifetimes) =>
            {
                extend_higher_ranked_lifetimes(&mut trait_bound.lifetimes, lifetime_params);
                Some(syn::TypeParamBound::Trait(trait_bound))
            }
            other => Some(other),
        }
    }

    let mut out = syn::Generics::default();
    for param in &generics.params {
        match param {
            syn::GenericParam::Lifetime(param)
                if retained_lifetimes.contains(&param.lifetime.ident.to_string()) =>
            {
                out.params.push(syn::GenericParam::Lifetime(syn::LifetimeParam::new(
                    param.lifetime.clone(),
                )));
            }
            syn::GenericParam::Lifetime(_) => {}
            syn::GenericParam::Type(param) => {
                let mut cloned = param.clone();
                cloned.bounds = cloned
                    .bounds
                    .into_iter()
                    .filter_map(|bound| {
                        late_bound_param_bound(bound, &stripped_params, &stripped_lifetimes)
                    })
                    .collect();
                out.params.push(syn::GenericParam::Type(cloned));
            }
            syn::GenericParam::Const(param) => {
                out.params.push(syn::GenericParam::Const(param.clone()));
            }
        }
    }

    if let Some(where_clause) = &generics.where_clause {
        let mut rewritten = syn::WhereClause {
            where_token: where_clause.where_token,
            predicates: Punctuated::new(),
        };
        for predicate in &where_clause.predicates {
            match predicate {
                syn::WherePredicate::Lifetime(_) => {}
                syn::WherePredicate::Type(predicate) => {
                    let mut cloned = predicate.clone();
                    if mentions_lifetime(&cloned.bounded_ty, &stripped_lifetimes) {
                        extend_higher_ranked_lifetimes(&mut cloned.lifetimes, &stripped_params);
                        rewritten.predicates.push(syn::WherePredicate::Type(cloned));
                        continue;
                    }
                    cloned.bounds = cloned
                        .bounds
                        .into_iter()
                        .filter_map(|bound| {
                            late_bound_param_bound(bound, &stripped_params, &stripped_lifetimes)
                        })
                        .collect();
                    if !cloned.bounds.is_empty() {
                        rewritten.predicates.push(syn::WherePredicate::Type(cloned));
                    }
                }
                other => rewritten.predicates.push(other.clone()),
            }
        }
        if !rewritten.predicates.is_empty() {
            out.where_clause = Some(rewritten);
        }
    }
    out
}

fn extract_doc_description(attrs: &[Attribute]) -> syn::Result<Option<Expr>> {
    enum DocPart {
        Line(String, proc_macro2::Span),
        Macro(Box<Expr>),
    }

    let mut parts = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("doc") {
            continue;
        }
        let syn::Meta::NameValue(name_value) = &attr.meta else {
            continue;
        };
        match &name_value.value {
            Expr::Macro(_) => parts.push(DocPart::Macro(Box::new(name_value.value.clone()))),
            Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(lit_str), .. }) => {
                let raw = lit_str.value();
                // Strip only the single conventional space after `///` while preserving
                // intentional indentation (e.g. bullet lists / code blocks) and blank lines.
                let stripped = raw.strip_prefix(' ').unwrap_or(&raw).trim_end().to_string();
                parts.push(DocPart::Line(stripped, lit_str.span()));
            }
            _ => {}
        }
    }

    // Trim leading and trailing blank doc lines.
    while matches!(parts.first(), Some(DocPart::Line(s, _)) if s.is_empty()) {
        parts.remove(0);
    }
    while matches!(parts.last(), Some(DocPart::Line(s, _)) if s.is_empty()) {
        parts.pop();
    }

    if parts.is_empty() {
        return Ok(None);
    }

    // Fast path: all doc attributes are plain string literals.
    if parts.iter().all(|p| matches!(p, DocPart::Line(_, _))) {
        let span = match &parts[0] {
            DocPart::Line(_, sp) => *sp,
            DocPart::Macro(_) => unreachable!(),
        };
        let joined = parts
            .into_iter()
            .map(|p| match p {
                DocPart::Line(s, _) => s,
                DocPart::Macro(_) => unreachable!(),
            })
            .collect::<Vec<_>>()
            .join("\n");
        return Ok(Some(Expr::Lit(syn::ExprLit {
            attrs: Vec::new(),
            lit: syn::Lit::Str(syn::LitStr::new(&joined, span)),
        })));
    }

    // Mixed path (contains `#[doc = include_str!(...)]` or similar macro expressions).
    let mut acc: Option<Expr> = None;
    for part in parts {
        let expr = match part {
            DocPart::Macro(e) => *e,
            DocPart::Line(s, sp) => Expr::Lit(syn::ExprLit {
                attrs: Vec::new(),
                lit: syn::Lit::Str(syn::LitStr::new(&s, sp)),
            }),
        };
        acc = match acc {
            Some(existing) => {
                Some(syn::parse2::<Expr>(quote! { concat!(#existing, "\n", #expr) })?)
            }
            None => Some(expr),
        };
    }
    Ok(acc)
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

#[cfg(test)]
mod tests {
    use super::expand_tool_fn;
    use quote::quote;

    #[test]
    fn rejects_invalid_exposure_value() {
        let err = expand_tool_fn(
            quote!(exposure = "invalid_mode"),
            quote!(
                async fn ping() {}
            ),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("exposure"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_non_function_item() {
        let err = expand_tool_fn(
            quote!(),
            quote!(
                struct NotAFunction;
            ),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("fn"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_unknown_attribute_field() {
        let err = expand_tool_fn(
            quote!(nonexistent_flag = true),
            quote!(
                async fn ping() {}
            ),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("Unknown field") || err.contains("nonexistent_flag"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rejects_output_and_output_schema_together() {
        let err = expand_tool_fn(
            quote!(output = MyOut, output_schema = custom_schema()),
            quote!(
                async fn ping() {}
            ),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("output") && err.contains("output_schema"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_self_receiver() {
        let err = expand_tool_fn(
            quote!(),
            quote!(
                async fn ping(&self) {}
            ),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("self") || err.contains("method"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_invalid_output_type_string() {
        let err = expand_tool_fn(
            quote!(output = "not a valid :: type <>"),
            quote!(
                async fn ping() {}
            ),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("invalid output type") || err.contains("Unknown value"),
            "unexpected error: {err}"
        );
    }
}
