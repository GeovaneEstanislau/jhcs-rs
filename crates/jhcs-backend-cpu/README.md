# jhcs-backend-cpu

`jhcs-backend-cpu` provides scalar reference implementations of JHCS numeric
operations. It is intended as a portable baseline and a correctness reference
for optimized backends, not as a hardware-dispatch layer.

The crate is in alpha and is not yet published on crates.io. Once the initial
release is approved, add it with:

```toml
jhcs-backend-cpu = "0.1.0"
```

## Example

```rust
use jhcs_backend_cpu::vector_add_f32_scalar;

let mut output = [0.0; 3];
vector_add_f32_scalar(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &mut output).unwrap();
assert_eq!(output, [5.0, 7.0, 9.0]);
```

## Runtime and limits

The crate supports `no_std` with `alloc`; it does not promise zero allocation.
Disable default features with `default-features = false` for `no_std` builds.
Its scalar implementations are the numerical reference for the SIMD backend;
the crate makes no performance claims. The APIs are experimental and may change
before the first stable release.

JHCS is also developed for the Jinn microkernel, but this backend does not
provide kernel integration itself. Jinn Ring 3 currently uses SSE2; AVX2/FMA
remain blocked there until XSAVE/XRSTOR support (IMP-06).

## Development and license

JHCS development uses AI-assisted tools alongside human review and automated
tests; this does not guarantee correctness.

The manifest currently declares `MIT OR Apache-2.0`, while the repository
contains only an Apache-2.0 `LICENSE`. Publication is blocked pending a license
decision and matching license texts.
