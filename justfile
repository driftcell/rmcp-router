set default-list := true

alias c := check
alias t := test

[group('dev')]
check:
    @echo ">> fmt"
    @just fmt
    @echo ">> clippy"
    @just clippy
    @echo ">> test"
    @just test
    @echo ">> examples"
    @just examples
    @echo ">> doc"
    @just doc
    @echo ">> test-docs"
    @just test-docs

[group('dev')]
fmt:
    @cargo fmt --all -- --check

[group('dev')]
clippy:
    @cargo clippy --locked --workspace --all-targets -- -D warnings
    @cargo clippy --locked --workspace --all-targets --features codemode-zh -- -D warnings
    @cargo clippy --locked --package rmcp-router --all-features --all-targets -- -D warnings
    @cargo clippy --locked --package rmcp-router --lib --no-default-features --features codemode-core -- -D warnings
    @cargo clippy --locked --package rmcp-router --all-targets --no-default-features --features macros,local -- -D warnings

[group('dev')]
test package="rmcp-router":
    @RUST_BACKTRACE=1 cargo test --locked --package rmcp-router-macros --lib
    @RUST_BACKTRACE=1 cargo test --locked --package {{ package }}
    @RUST_BACKTRACE=1 cargo test --locked --package {{ package }} --no-default-features --features codemode-core --lib
    @RUST_BACKTRACE=1 cargo test --locked --package {{ package }} --features codemode-zh
    @RUST_BACKTRACE=1 cargo test --locked --package {{ package }} --features local
    @RUST_BACKTRACE=1 cargo test --locked --package {{ package }} --all-features

[group('dev')]
examples:
    @cargo run --locked --package rmcp-router --example basic_router
    @cargo run --locked --package rmcp-router --features codemode --example codemode_workspace
    @cargo run --locked --package rmcp-router --features codemode-zh --example codemode_zh_search
    @cargo run --locked --package rmcp-router --features codemode --example codemode_hybrid_search
    @cargo run --locked --package rmcp-router --features local,codemode --example local_with_codemode
    @cargo run --locked --package rmcp-router --no-default-features --features macros,codemode-core --example codemode_core_custom_executor

[group('ci')]
doc:
    @RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps --all-features
    @RUSTDOCFLAGS="-D warnings" cargo doc --locked --package rmcp-router --no-deps --no-default-features

[group('ci')]
doc-docsrs:
    @RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +nightly doc --locked --workspace --no-deps --all-features

[group('ci')]
test-docs:
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc --no-default-features
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc --no-default-features --features codemode-core
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc --features codemode
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc --all-features
