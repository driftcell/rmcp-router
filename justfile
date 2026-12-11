set default-list := true

default:
    @just --list

check:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo clippy --workspace --all-targets --features codemode -- -D warnings
    cargo clippy --workspace --all-targets --features codemode-zh -- -D warnings
    cargo check --workspace --features local
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --features codemode
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --features codemode-zh
    cargo test --workspace
    cargo test --workspace --features codemode
    cargo test --workspace --features codemode-zh

fmt:
    cargo fmt --all
