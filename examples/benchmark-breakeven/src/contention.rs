use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use jhcs_broker::{ComputeBroker, WorkloadClass, WorkloadLatencyEstimates};
use jhcs_core::buffer::BufferSet;
use jhcs_core::capabilities::{ComputeRequirements, ParallelismClass};
use jhcs_core::task::{ComputeTask, TaskId, TaskStatus, OP_VECTOR_ADD};

const SAMPLE_COUNT: usize = 1_000;
const INTERACTIVE_ELEMENTS: usize = 16_384;
const BACKGROUND_ELEMENTS: usize = 1_048_576;
const BACKGROUND_MAX_CHUNK_ELEMENTS: usize = 16_384;

#[derive(Clone, Copy)]
struct Percentiles {
    p50: u128,
    p95: u128,
    p99: u128,
}

pub fn run() -> Result<(), Box<dyn Error>> {
    let task = vector_add_task(1);
    let a = vec![1.25_f32; INTERACTIVE_ELEMENTS];
    let b = vec![2.5_f32; INTERACTIVE_ELEMENTS];
    let mut output = vec![0.0_f32; INTERACTIVE_ELEMENTS];
    let estimates = WorkloadLatencyEstimates::default();
    let mut foreground_broker = ComputeBroker::new();

    collect_samples(
        &mut foreground_broker,
        &task,
        &a,
        &b,
        &mut output,
        estimates,
        SAMPLE_COUNT / 10,
    )?;
    let alone_samples = collect_samples(
        &mut foreground_broker,
        &task,
        &a,
        &b,
        &mut output,
        estimates,
        SAMPLE_COUNT,
    )?;

    let stop = Arc::new(AtomicBool::new(false));
    let background_batches = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(Barrier::new(2));
    let worker_stop = Arc::clone(&stop);
    let worker_batches = Arc::clone(&background_batches);
    let worker_barrier = Arc::clone(&start_barrier);

    let worker = thread::spawn(move || -> Result<(), String> {
        let task = vector_add_task(2);
        let a = vec![0.75_f32; BACKGROUND_ELEMENTS];
        let b = vec![1.5_f32; BACKGROUND_ELEMENTS];
        let mut output = vec![0.0_f32; BACKGROUND_ELEMENTS];
        let mut broker = ComputeBroker::new();
        worker_barrier.wait();

        while !worker_stop.load(Ordering::Acquire) {
            let result = broker.execute_vector_add_for_workload(
                &task,
                &a,
                &b,
                &mut output,
                WorkloadClass::BackgroundBatch,
                WorkloadLatencyEstimates::default(),
                BACKGROUND_MAX_CHUNK_ELEMENTS,
                thread::yield_now,
            );
            if result.status != TaskStatus::Completed {
                return Err(format!("background task failed: {:?}", result.error));
            }
            worker_batches.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    });

    let concurrent_result = {
        start_barrier.wait();
        collect_samples(
            &mut foreground_broker,
            &task,
            &a,
            &b,
            &mut output,
            estimates,
            SAMPLE_COUNT,
        )
    };
    stop.store(true, Ordering::Release);
    worker
        .join()
        .map_err(|_| io::Error::new(io::ErrorKind::Other, "background worker panicked"))?
        .map_err(|error| io::Error::new(io::ErrorKind::Other, error))?;

    let concurrent_samples = concurrent_result?;
    let alone = summarize(alone_samples);
    let concurrent = summarize(concurrent_samples);
    let batch_count = background_batches.load(Ordering::Relaxed);
    let report = render_report(alone, concurrent, batch_count);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "workspace root not found"))?;
    let docs = root.join("docs").join("benchmarks");
    fs::create_dir_all(&docs)?;
    let markdown_path = docs.join("JHCS_CONTENTION_AND_SIMD_BENCHMARK.md");
    let json_path = docs.join("JHCS_CONTENTION_AND_SIMD_BENCHMARK.json");
    fs::write(&markdown_path, report.0)?;
    fs::write(&json_path, report.1)?;
    println!("[BENCH] Markdown: {}", markdown_path.display());
    println!("[BENCH] JSON: {}", json_path.display());
    println!(
        "[BENCH] background_batches={} foreground_samples={} concurrent_samples={}",
        batch_count, SAMPLE_COUNT, SAMPLE_COUNT
    );
    Ok(())
}

fn vector_add_task(id: u64) -> ComputeTask {
    ComputeTask::new(
        TaskId::new(id),
        OP_VECTOR_ADD,
        BufferSet::new(),
        BufferSet::new(),
    )
    .with_requirements(ComputeRequirements {
        min_memory_bytes: 0,
        parallelism: ParallelismClass::Vectorized256,
        precision: jhcs_core::buffer::Precision::Float32,
        allow_fallback: true,
    })
}

fn collect_samples(
    broker: &mut ComputeBroker,
    task: &ComputeTask,
    a: &[f32],
    b: &[f32],
    output: &mut [f32],
    estimates: WorkloadLatencyEstimates,
    count: usize,
) -> Result<Vec<u128>, Box<dyn Error>> {
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let start = Instant::now();
        let result = broker.execute_vector_add_for_workload(
            task,
            a,
            b,
            output,
            WorkloadClass::InteractiveForeground,
            estimates,
            1,
            || {},
        );
        let elapsed = start.elapsed().as_nanos();
        if result.status != TaskStatus::Completed {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("interactive task failed: {:?}", result.error),
            )
            .into());
        }
        samples.push(elapsed);
    }
    Ok(samples)
}

fn summarize(mut samples: Vec<u128>) -> Percentiles {
    samples.sort_unstable();
    Percentiles {
        p50: percentile(&samples, 50),
        p95: percentile(&samples, 95),
        p99: percentile(&samples, 99),
    }
}

fn percentile(sorted_samples: &[u128], percentile: usize) -> u128 {
    let rank = (sorted_samples.len() * percentile + 99) / 100;
    sorted_samples[rank.saturating_sub(1)]
}

fn render_report(
    alone: Percentiles,
    concurrent: Percentiles,
    background_batches: usize,
) -> (String, String) {
    let markdown = format!(
        "# JHCS Contention and SIMD Benchmark\n\n\
         > Run this report with `cargo run --release -p benchmark-breakeven -- benchmark-jrcb-compute`.\n\
         > Measurements below are generated from the current host at execution time; they are not portable performance claims.\n\n\
         ## Environment and method\n\n\
         - OS: `{}`; architecture: `{}`; JHCS package version: `{}`.\n\
         - Foreground vector-add length: `{}` `f32` elements; `{}` measured samples per state.\n\
         - Background vector-add length: `{}` `f32` elements; maximum chunk: `{}` elements.\n\
         - Background yields cooperatively with `std::thread::yield_now()` between chunks.\n\
         - The interactive path is measured first without a worker, then with one background worker active.\n\
         - Background batches completed during the concurrent measurement: `{}`.\n\
         - Latency includes broker dispatch and kernel execution, measured by host `Instant` in nanoseconds.\n\
         - Percentiles use the nearest-rank method. This is a synthetic vector-add workload on one Windows x86_64 host.\n\
         - CPU/GPU model and power consumption were not recorded; the contention run did not execute a GPU kernel.\n\
         - Backend estimates were not injected into this benchmark; dispatch uses the broker's existing policy unless measured history is available.\n\n\
         ## Interactive foreground latency\n\n\
         | State | p50 (ns) | p95 (ns) | p99 (ns) |\n\
         | :--- | ---: | ---: | ---: |\n\
         | Alone | {} | {} | {} |\n\
         | Concurrent with background | {} | {} | {} |\n\n\
         ## Numerical validation\n\n\
         `layer_norm_f32`: tests compare scalar and optimized outputs with `atol=2e-5`, `rtol=2e-5` on 64-byte-aligned buffers. `rgba_blend_over_u8`: tests require exact byte equality against the scalar reference. See the unit-test output for this run.\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        env!("CARGO_PKG_VERSION"),
        INTERACTIVE_ELEMENTS,
        SAMPLE_COUNT,
        BACKGROUND_ELEMENTS,
        BACKGROUND_MAX_CHUNK_ELEMENTS,
        background_batches,
        alone.p50,
        alone.p95,
        alone.p99,
        concurrent.p50,
        concurrent.p95,
        concurrent.p99,
    );
    let json = format!(
        "{{\n  \"os\": \"{}\",\n  \"arch\": \"{}\",\n  \"package_version\": \"{}\",\n  \"foreground_elements\": {},\n  \"background_elements\": {},\n  \"background_max_chunk_elements\": {},\n  \"samples_per_state\": {},\n  \"background_batches\": {},\n  \"clock\": \"std::time::Instant\",\n  \"unit\": \"ns\",\n  \"interactive_alone\": {{\"p50\": {}, \"p95\": {}, \"p99\": {}}},\n  \"interactive_with_background\": {{\"p50\": {}, \"p95\": {}, \"p99\": {}}}\n}}\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        env!("CARGO_PKG_VERSION"),
        INTERACTIVE_ELEMENTS,
        BACKGROUND_ELEMENTS,
        BACKGROUND_MAX_CHUNK_ELEMENTS,
        SAMPLE_COUNT,
        background_batches,
        alone.p50,
        alone.p95,
        alone.p99,
        concurrent.p50,
        concurrent.p95,
        concurrent.p99,
    );
    (markdown, json)
}
