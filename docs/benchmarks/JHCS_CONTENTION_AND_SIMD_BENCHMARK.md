# JHCS Contention and SIMD Benchmark

> Run this report with `cargo run --release -p benchmark-breakeven -- benchmark-jrcb-compute`.
> Measurements below are generated from the current host at execution time; they are not portable performance claims.

## Environment and method

- OS: `windows`; architecture: `x86_64`; JHCS package version: `0.1.0`.
- Foreground vector-add length: `16384` `f32` elements; `1000` measured samples per state.
- Background vector-add length: `1048576` `f32` elements; maximum chunk: `16384` elements.
- Background yields cooperatively with `std::thread::yield_now()` between chunks.
- The interactive path is measured first without a worker, then with one background worker active.
- Background batches completed during the concurrent measurement: `8`.
- Latency includes broker dispatch and kernel execution, measured by host `Instant` in nanoseconds.
- Percentiles use the nearest-rank method. This is a synthetic vector-add workload on one Windows x86_64 host.
- CPU/GPU model and power consumption were not recorded; the contention run did not execute a GPU kernel.
- Backend estimates were not injected into this benchmark; dispatch uses the broker's existing policy unless measured history is available.

## Interactive foreground latency

| State | p50 (ns) | p95 (ns) | p99 (ns) |
| :--- | ---: | ---: | ---: |
| Alone | 5600 | 5800 | 6200 |
| Concurrent with background | 5100 | 5200 | 5700 |

## Numerical validation

`layer_norm_f32`: tests compare scalar and optimized outputs with `atol=2e-5`, `rtol=2e-5` on 64-byte-aligned buffers. `rgba_blend_over_u8`: tests require exact byte equality against the scalar reference. See the unit-test output for this run.
