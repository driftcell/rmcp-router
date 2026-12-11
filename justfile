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
    @cargo clippy --locked --package rmcp-router --lib --no-default-features --features codemode -- -D warnings
    @cargo clippy --locked --package rmcp-router --lib --no-default-features --features macros,local -- -D warnings

[group('dev')]
test package="rmcp-router":
    @RUST_BACKTRACE=1 cargo test --locked --package {{ package }}
    @RUST_BACKTRACE=1 cargo test --locked --package {{ package }} --features codemode-zh

[group('ci')]
doc:
    @RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps --features codemode-zh
    @RUSTDOCFLAGS="-D warnings" cargo doc --locked --package rmcp-router --no-deps --no-default-features

[group('ci')]
doc-docsrs:
    @RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +nightly doc --locked --workspace --no-deps --features codemode-zh

[group('ci')]
test-docs:
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc --no-default-features
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc --features codemode
    @RUSTDOCFLAGS="-D warnings" cargo test --locked --package rmcp-router --doc --features codemode-zh
