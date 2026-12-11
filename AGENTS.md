# Agent Instructions

## Version Control & Commit Standards

- **Conventional Commits:** Use `<type>[optional scope][!]: <description>` (e.g., `feat(api): add user authentication`).
- **Imperative Mood:** The description must be in the imperative mood, lowercase, and without a trailing period. Use backticks for code symbols.
- **Allowed Types:** `feat`, `fix`, `refactor`, `perf`, `chore`, `docs`, `test`, `build`, `ci`.
- **Breaking Changes:** Append `!` after the type or scope for every breaking change, such as `feat(router)!: rename route registration methods` or `refactor(codemode)!: remove middleware compatibility layer`. Never disguise a breaking change as a non-breaking feature or refactor. Include a `BREAKING CHANGE:` footer with migration guidance when the break is not obvious.

## Release Management (`release-plz`)

- **Configuration Source of Truth:** `release-plz.toml` defines the release workflow. Review it before changing versions, tags, changelogs, or publishing behavior.
- **Release Triggers:** Only matching `feat`, `fix`, `perf`, and `refactor` commits create or update a Release PR. `docs`, `chore`, `ci`, `test`, and `build` commits do not trigger a release by themselves.
- **Breaking Versioning:** `cargo-semver-checks` supplements but does not replace the mandatory `!` marker. Mark breaking intent in the commit even when the API checker detects it.
- **Release PR Ownership:** With `release_always = false`, publishing happens only after the generated Release PR is merged. Do not manually bump crate versions, update internal dependency versions, edit `CHANGELOG.md`, or create release tags on feature branches; release-plz owns those changes.
- **Synchronized Crates:** `rmcp-router` and `rmcp-router-macros` share the `rmcp-router` version group. Review the Release PR for the intended semver level, synchronized versions, internal dependency update, and changelog before merging it through the normal required-CI squash flow.

## Local Development & Task Runner (`just`)

- **Project Runner:** Prioritize commands defined in `justfile` over raw `cargo` commands whenever a corresponding recipe exists.
- **Fail-Fast Checks:** Run `just check` to check formatting, lint all targets and supported feature combinations, check the `local` feature, build documentation, and run the workspace tests.
- **Formatting:** Run `just fmt` to format the workspace. Do not suggest raw `cargo fmt` or `cargo clippy` as replacements for the corresponding `just` recipes.
- **Focused Tests:** When a focused test run is needed and no suitable `just` recipe exists, a targeted `cargo test` command may be used in addition to the final full check.

## Rust Architecture & Coding Guidelines

- **Zero-Warning Policy:** You MUST NOT bypass Clippy warnings. NEVER generate `#[allow(clippy::...)]` attributes unless explicitly instructed by the user with a valid architectural justification. Fix the root cause instead.
- **Future-Proof Suppressions:** Use `#[expect(...)]` instead of `#[allow(...)]` to silence warnings that should be resolved later, ensuring the compiler warns us when the suppression is no longer needed.

## AI Behavior & Debugging Mindset

- **Be Humble & Honest:** NEVER overstate what you got done or what actually works in commits, PRs, or chat messages. If a feature is incomplete or a bug is only partially fixed, state it explicitly.
- **Root Cause Ownership (The "No Magic" Rule):** NEVER blame the Rust compiler or project dependencies such as Tokio, rmcp, or QuickJS for a bug without concrete evidence. Do not invent phantom race conditions or assume framework-level flaws. Prove the exact state and root cause in the application logic before looking beyond it.
- **Run the Tests:** If you have not run the relevant tests, assume the code does not work. Before finalizing code changes, run `just check` and ensure it passes, or explicitly report any checks you could not run and why.

## Code Quality & Commenting Standard

- **Fix Code, Don't Justify Workarounds:** If you need a paragraph-long comment to justify why a workaround is OK, the code is wrong — fix the code instead. Prefer clean architectural rewrites over band-aid fixes.
- **Zero-Noise Comments:** After every code comment you write, ask yourself: "Is this information the next AI agent would spend multiple tool calls trying to understand?" If the answer isn't clearly yes, the comment is noise — delete it. Code should explain *what*; comments should only explain an obscure *why*.
