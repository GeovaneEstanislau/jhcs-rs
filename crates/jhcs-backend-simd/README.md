# jhcs-backend-simd

`jhcs-backend-simd` provides x86 SIMD implementations for selected JHCS
operations, with runtime dispatch and scalar fallbacks. The scalar backend is
the reference for numerical comparison.

The crate is in alpha and is not yet published on crates.io. Once the initial
release is approved, add it with:

```toml
jhcs-backend-simd = "0.1.0"
```

## Example

```rust
use jhcs_backend_simd::reduce_sum_f32;

assert_eq!(reduce_sum_f32(&[1.0, 2.0, 3.0]), 6.0);
```

By default, supported hosted x86_64 builds select SIMD kernels only after
runtime feature detection. The `force-scalar` feature disables SIMD dispatch
for testing or constrained deployments:

```text
cargo test -p jhcs-backend-simd --features force-scalar
```

## Runtime and limits

The crate supports `no_std` with `alloc`; disable default features with
`default-features = false`. The `x86_64-unknown-none` target uses a soft-float
ABI incompatible with Rust `target_feature` SIMD functions, so this target uses
the scalar path. Jinn Ring 3 currently uses SSE2; AVX2/FMA remain blocked until
the kernel implements XSAVE/XRSTOR and enables the required XCR0 state (IMP-06).
Host-side AVX2/FMA detection does not establish support in Jinn or performance
on physical hardware.

The APIs are experimental and may change before the first stable release. No
production-readiness or performance claim is made.

## Development and license

JHCS development uses AI-assisted tools alongside human review and automated
tests; this does not guarantee correctness.

The manifest currently declares `MIT OR Apache-2.0`, while the repository
contains only an Apache-2.0 `LICENSE`. Publication is blocked pending a license
decision and matching license texts.
