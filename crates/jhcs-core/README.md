# jhcs-core

`jhcs-core` defines the task, buffer, capability, and dependency-graph contracts
used by the Jinn Heterogeneous Compute Service (JHCS). It models computation;
it does not execute kernels or select hardware.

The crate is in alpha and is not yet published on crates.io. Once the initial
release is approved, add it with:

```toml
jhcs-core = "0.1.0"
```

## Example

```rust
use jhcs_core::{BufferSet, ComputeGraph, ComputeTask, TaskId, OP_RELU};

let mut graph = ComputeGraph::new();
graph
    .add_task(ComputeTask::new(
        TaskId::new(1),
        OP_RELU,
        BufferSet::new(),
        BufferSet::new(),
    ))
    .unwrap();
assert_eq!(graph.execution_batches().unwrap().len(), 1);
```

## Runtime and limits

The crate supports `no_std` with `alloc`; graph and task collections allocate
memory. Disable default features with `default-features = false` when integrating
it into a `no_std` application. The APIs are experimental and may change before
the first stable release.

JHCS also contains a Jinn platform adapter, but `jhcs-core` itself does not
access kernel services or provide hardware integration. Jinn Ring 3 currently
uses SSE2; AVX2/FMA use there remains blocked until the kernel has XSAVE/XRSTOR
support (IMP-06). Host SIMD capability is not evidence of AVX2 support in Jinn.

## Development and license

JHCS development uses AI-assisted tools alongside human review and automated
tests; this does not guarantee correctness.

The manifest currently declares `MIT OR Apache-2.0`, while the repository
contains only an Apache-2.0 `LICENSE`. Publication is blocked pending a license
decision and matching license texts.
