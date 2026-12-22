# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.13.1](https://github.com/driftcell/rmcp-router/compare/v0.13.0...v0.13.1) - 2026-12-22

### Fixed

- *(codemode)* fix schema edge cases in TypeScript declarations ([#49](https://github.com/driftcell/rmcp-router/pull/49))
- *(codemode)* harden QuickJS preprocessing and error reporting ([#51](https://github.com/driftcell/rmcp-router/pull/51))
- *(router)* honor registration order for Overwrite collisions ([#50](https://github.com/driftcell/rmcp-router/pull/50))
- *(server)* return fallback argument errors as tool results ([#48](https://github.com/driftcell/rmcp-router/pull/48))
- *(macros)* preserve lifetimes in borrowed-state tool wrappers ([#45](https://github.com/driftcell/rmcp-router/pull/45))
- *(codemode)* preserve chronological order in streaming head-tail text ([#46](https://github.com/driftcell/rmcp-router/pull/46))
- *(codemode)* align group filter and inline browse limit handling ([#47](https://github.com/driftcell/rmcp-router/pull/47))

## [0.13.0](https://github.com/driftcell/rmcp-router/compare/v0.12.0...v0.13.0) - 2026-12-15

### Added

- *(codemode)* [**breaking**] retain head and rolling tail for truncated output ([#39](https://github.com/driftcell/rmcp-router/pull/39))

### Other

- use expect instead of allow for shared fixtures ([#38](https://github.com/driftcell/rmcp-router/pull/38))

## [0.12.0](https://github.com/driftcell/rmcp-router/compare/v0.11.0...v0.12.0) - 2026-12-14

### Fixed

- *(codemode)* [**breaking**] default RenderConfig execute results to compact JSON ([#36](https://github.com/driftcell/rmcp-router/pull/36))

### Other

- add overview image to readme ([#35](https://github.com/driftcell/rmcp-router/pull/35))

## [0.11.0](https://github.com/driftcell/rmcp-router/compare/v0.10.0...v0.11.0) - 2026-12-14

### Added

- *(codemode)* [**breaking**] harden codemode execution and validation ([#33](https://github.com/driftcell/rmcp-router/pull/33))

### Other

- expand docs.rs examples and doctests ([#32](https://github.com/driftcell/rmcp-router/pull/32))

## [0.10.0](https://github.com/driftcell/rmcp-router/compare/v0.9.0...v0.10.0) - 2026-12-13

### Added

- *(codemode)* [**breaking**] add vector-only recall and backend validation
- *(codemode)* [**breaking**] add hybrid retrieval and reranking

## [0.9.0](https://github.com/driftcell/rmcp-router/compare/v0.8.0...v0.9.0) - 2026-12-13

### Added

- *(codemode)* [**breaking**] add builder middleware and scoped policy inheritance

## [0.8.0](https://github.com/driftcell/rmcp-router/compare/v0.7.0...v0.8.0) - 2026-12-13

### Fixed

- [**breaking**] resolve audited router and code mode edge cases

## [0.7.0](https://github.com/driftcell/rmcp-router/compare/v0.6.0...v0.7.0) - 2026-12-12

### Added

- *(router)* [**breaking**] expand fallback, middleware, and codemode APIs ([#23](https://github.com/driftcell/rmcp-router/pull/23))

## [0.6.0](https://github.com/driftcell/rmcp-router/compare/v0.5.0...v0.6.0) - 2026-12-12

### Added

- *(codemode)* [**breaking**] chain code mode builders from `McpServer`

## [0.5.0](https://github.com/driftcell/rmcp-router/compare/v0.4.1...v0.5.0) - 2026-12-12

### Added

- [**breaking**] add tracing and harden extension APIs ([#20](https://github.com/driftcell/rmcp-router/pull/20))
- *(codemode)* [**breaking**] add pluggable executors and stateful servers ([#18](https://github.com/driftcell/rmcp-router/pull/18))

## [0.4.1](https://github.com/driftcell/rmcp-router/compare/v0.4.0...v0.4.1) - 2026-12-11

### Fixed

- *(codemode)* preserve utf-8 boundaries in tokenizer ([#16](https://github.com/driftcell/rmcp-router/pull/16))

## [0.4.0](https://github.com/driftcell/rmcp-router/compare/v0.3.0...v0.4.0) - 2026-12-11

### Added

- *(router)* [**breaking**] add search metadata to tool routes ([#14](https://github.com/driftcell/rmcp-router/pull/14))

## [0.3.0](https://github.com/driftcell/rmcp-router/compare/v0.2.0...v0.3.0) - 2026-12-11

### Added

- *(router)* add batch tool registration ([#12](https://github.com/driftcell/rmcp-router/pull/12))
- *(router)* add typed middleware and borrowed state ([#10](https://github.com/driftcell/rmcp-router/pull/10))

### Other

- *(readme)* center title and badges ([#9](https://github.com/driftcell/rmcp-router/pull/9))
- *(readme)* add project badges ([#6](https://github.com/driftcell/rmcp-router/pull/6))

## [0.2.0](https://github.com/driftcell/rmcp-router/compare/v0.1.0...v0.2.0) - 2026-12-11

### Other

- *(codemode)* compile catalog from router manifest ([#4](https://github.com/driftcell/rmcp-router/pull/4))

## [0.1.0](https://github.com/driftcell/rmcp-router/releases/tag/v0.1.0) - 2026-12-11

### Added

- add hierarchical mcp router with optional code mode
