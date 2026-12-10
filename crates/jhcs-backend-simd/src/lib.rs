#![cfg_attr(not(feature = "std"), no_std)]

//! # JHCS Backend SIMD — Vectorized CPU Backend
//!
//! Provides optimized vector SIMD math kernels with dynamic CPUID detection
//! and guaranteed fallback to scalar execution.
//!
//! # Example
//!
//! ```
//! use jhcs_backend_simd::reduce_sum_f32;
//!
//! assert_eq!(reduce_sum_f32(&[1.0, 2.0, 3.0]), 6.0);
//! ```

extern crate alloc;

pub mod matmul;
pub mod ops;

pub use matmul::{matmul_f32_simd, vector_add_f32_simd};
pub use ops::{
    alpha_blend_rgba_batch_instrumented, alpha_blend_rgba_batch_simd, box_blur_rgba_simd,
    conv2d_f32, conv2d_f32_instrumented, conv2d_f32_scalar, layer_norm_f32, layer_norm_f32_scalar,
    reduce_sum_f32, reduce_sum_f32_instrumented, reduce_sum_f32_scalar, rgba_blend_over_u8,
    rgba_blend_over_u8_instrumented, rgba_blend_over_u8_scalar, scale_image_rgba_simd,
    DispatchBackend, DispatchMetrics,
};

use alloc::string::ToString;
use jhcs_core::capabilities::{
    BackendDescriptor, BackendKind, ComputeCapabilities, ParallelismClass,
};
use jhcs_core::contracts::ComputeBackend as ComputeBackendContract;
use jhcs_core::task::{ComputeResult, TaskId};

pub struct SimdBackend {
    capabilities: ComputeCapabilities,
    descriptor: BackendDescriptor,
    has_avx2: bool,
    has_sse: bool,
}

impl SimdBackend {
    pub fn new() -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            feature = "std",
            not(target_os = "none"),
            not(feature = "force-scalar")
        ))]
        let (has_avx, has_sse) = (
            is_x86_feature_detected!("avx2"),
            is_x86_feature_detected!("sse2"),
        );

        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "std"),
            not(target_os = "none"),
            not(feature = "force-scalar")
        ))]
        let (has_avx, has_sse) = (ops::detect_avx2_fma().0, true);

        // The x86_64-unknown-none target uses a soft-float ABI that is incompatible
        // with target_feature SIMD functions; force-scalar also disables dispatch.
        #[cfg(any(
            not(target_arch = "x86_64"),
            target_os = "none",
            feature = "force-scalar"
        ))]
        let (has_avx, has_sse) = (false, false);

        let max_parallelism = if has_avx {
            ParallelismClass::Vectorized256
        } else if has_sse {
            ParallelismClass::Vectorized128
        } else {
            ParallelismClass::Sequential
        };

        Self {
            capabilities: ComputeCapabilities {
                kind: BackendKind::CpuSimd,
                max_buffer_size_bytes: usize::MAX,
                max_workgroup_size: 8,
                supports_fp64: true,
                supports_fp32: true,
                supports_int32: true,
                max_parallelism,
                supported_operations: alloc::vec![
                    "matmul".to_string(),
                    "vector_add".to_string(),
                    "relu".to_string(),
                    "conv2d".to_string(),
                    "reduce_sum".to_string(),
                ],
            },
            descriptor: BackendDescriptor {
                id: "cpu-simd-opt",
                kind: BackendKind::CpuSimd,
                name: if has_avx {
                    "JHCS CPU SIMD (AVX2-enabled)".to_string()
                } else if has_sse {
                    "JHCS CPU SIMD (SSE2-enabled)".to_string()
                } else {
                    "JHCS CPU SIMD (Scalar Fallback)".to_string()
                },
                is_available: has_avx || has_sse,
                memory_capacity_bytes: usize::MAX,
            },
            has_avx2: has_avx,
            has_sse,
        }
    }

    pub fn capabilities(&self) -> &ComputeCapabilities {
        &self.capabilities
    }

    pub fn descriptor(&self) -> &BackendDescriptor {
        &self.descriptor
    }

    /// Returns whether the AVX2 path is available; retained for API compatibility.
    pub fn has_avx(&self) -> bool {
        self.has_avx2
    }

    /// Returns whether an AVX2 execution path is available on this target.
    pub fn has_avx2(&self) -> bool {
        self.has_avx2
    }

    pub fn has_sse(&self) -> bool {
        self.has_sse
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_matmul(
        &self,
        task_id: TaskId,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> ComputeResult {
        match matmul_f32_simd(a, b, c, m, k, n) {
            Ok(()) => ComputeResult::success(task_id, BackendKind::CpuSimd, 0),
            Err(e) => ComputeResult::failure(task_id, BackendKind::CpuSimd, e),
        }
    }

    pub fn execute_vector_add(
        &self,
        task_id: TaskId,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) -> ComputeResult {
        match vector_add_f32_simd(a, b, c) {
            Ok(()) => ComputeResult::success(task_id, BackendKind::CpuSimd, 0),
            Err(e) => ComputeResult::failure(task_id, BackendKind::CpuSimd, e),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_conv2d(
        &self,
        task_id: TaskId,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        kernel: &[f32],
        k_h: usize,
        k_w: usize,
        output: &mut [f32],
    ) -> ComputeResult {
        conv2d_f32(input, in_h, in_w, kernel, k_h, k_w, output);
        ComputeResult::success(task_id, BackendKind::CpuSimd, 0)
    }

    pub fn execute_reduce_sum(&self, task_id: TaskId, input: &[f32]) -> (f32, ComputeResult) {
        let sum = reduce_sum_f32(input);
        (
            sum,
            ComputeResult::success(task_id, BackendKind::CpuSimd, 0),
        )
    }
}

impl ComputeBackendContract for SimdBackend {
    fn id(&self) -> &'static str {
        "cpu-simd-opt"
    }

    fn kind(&self) -> BackendKind {
        BackendKind::CpuSimd
    }

    fn is_available(&self) -> bool {
        self.has_sse || self.has_avx2
    }

    fn capabilities(&self) -> &ComputeCapabilities {
        &self.capabilities
    }
}

impl Default for SimdBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jhcs_backend_cpu::CpuBackend;

    #[repr(align(64))]
    struct AlignedF32([f32; 64]);

    #[repr(align(64))]
    struct AlignedBytes([u8; 64]);

    fn verify_matmul_parity(m: usize, k: usize, n: usize) {
        let mut a = alloc::vec![0.0f32; m * k];
        let mut b = alloc::vec![0.0f32; k * n];

        for (i, value) in a.iter_mut().enumerate() {
            *value = ((i * 17 + 3) % 100) as f32 * 0.05;
        }
        for (i, value) in b.iter_mut().enumerate() {
            *value = ((i * 31 + 7) % 100) as f32 * 0.05;
        }

        let mut c_scalar = alloc::vec![0.0f32; m * n];
        let mut c_simd = alloc::vec![0.0f32; m * n];

        let cpu = CpuBackend::new();
        cpu.execute_matmul(
            jhcs_core::task::TaskId::new(1),
            &a,
            &b,
            &mut c_scalar,
            m,
            k,
            n,
        );

        matmul_f32_simd(&a, &b, &mut c_simd, m, k, n).expect("SIMD matmul should succeed");

        for i in 0..c_scalar.len() {
            let diff = (c_scalar[i] - c_simd[i]).abs();
            let max_val = c_scalar[i].abs().max(1.0);
            let rel_diff = diff / max_val;
            assert!(
                diff < 1e-3 || rel_diff < 1e-4,
                "Parity failure at {}: scalar={}, simd={}, diff={}, rel_diff={}",
                i,
                c_scalar[i],
                c_simd[i],
                diff,
                rel_diff
            );
        }
    }

    #[test]
    fn test_simd_vs_scalar_numerical_equivalence_arbitrary() {
        verify_matmul_parity(16, 32, 24);
    }

    #[test]
    fn test_simd_vs_scalar_numerical_equivalence_64x64() {
        verify_matmul_parity(64, 64, 64);
    }

    #[test]
    fn test_simd_vs_scalar_numerical_equivalence_256x256() {
        verify_matmul_parity(256, 256, 256);
    }

    #[test]
    fn test_simd_vs_scalar_numerical_equivalence_1024x1024() {
        verify_matmul_parity(1024, 1024, 1024);
    }

    #[test]
    fn test_reduce_sum_parity() {
        let sizes = [0, 1, 7, 8, 15, 31, 32, 64, 127, 256, 1024, 65536];
        for &sz in &sizes {
            let mut data = alloc::vec![0.0f32; sz];
            for (i, value) in data.iter_mut().enumerate() {
                *value = ((i * 13 + 5) % 100) as f32 * 0.02 - 1.0;
            }

            let sum_scalar = reduce_sum_f32_scalar(&data);
            let sum_simd = reduce_sum_f32(&data);

            let diff = (sum_scalar - sum_simd).abs();
            let tolerance = 1e-3 * (sz as f32).max(1.0);
            assert!(
                diff <= tolerance,
                "Reduce sum mismatch for size {}: scalar={}, simd={}, diff={}, tol={}",
                sz,
                sum_scalar,
                sum_simd,
                diff,
                tolerance
            );
        }
    }

    #[test]
    fn test_conv2d_parity() {
        // Test case 1: 3x3 kernel on 16x16
        {
            let in_h = 16;
            let in_w = 16;
            let k_h = 3;
            let k_w = 3;
            let out_h = in_h - k_h + 1;
            let out_w = in_w - k_w + 1;

            let mut input = alloc::vec![0.0f32; in_h * in_w];
            for (i, value) in input.iter_mut().enumerate() {
                *value = (i % 20) as f32 * 0.1;
            }

            let kernel = [
                0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625,
            ];

            let mut out_scalar = alloc::vec![0.0f32; out_h * out_w];
            let mut out_simd = alloc::vec![0.0f32; out_h * out_w];

            conv2d_f32_scalar(
                &input,
                in_w,
                &kernel,
                k_h,
                k_w,
                &mut out_scalar,
                out_h,
                out_w,
            );
            conv2d_f32(&input, in_h, in_w, &kernel, k_h, k_w, &mut out_simd);

            for i in 0..out_scalar.len() {
                let diff = (out_scalar[i] - out_simd[i]).abs();
                assert!(
                    diff < 1e-4,
                    "Conv2D mismatch at {}: scalar={}, simd={}, diff={}",
                    i,
                    out_scalar[i],
                    out_simd[i],
                    diff
                );
            }
        }

        // Test case 2: 5x5 kernel on 32x32
        {
            let in_h = 32;
            let in_w = 32;
            let k_h = 5;
            let k_w = 5;
            let out_h = in_h - k_h + 1;
            let out_w = in_w - k_w + 1;

            let mut input = alloc::vec![0.0f32; in_h * in_w];
            for (i, value) in input.iter_mut().enumerate() {
                *value = ((i * 7 + 11) % 50) as f32 * 0.05;
            }

            let mut kernel = [0.0f32; 25];
            for (i, value) in kernel.iter_mut().enumerate() {
                *value = ((i * 3 + 1) % 10) as f32 * 0.01;
            }

            let mut out_scalar = alloc::vec![0.0f32; out_h * out_w];
            let mut out_simd = alloc::vec![0.0f32; out_h * out_w];

            conv2d_f32_scalar(
                &input,
                in_w,
                &kernel,
                k_h,
                k_w,
                &mut out_scalar,
                out_h,
                out_w,
            );
            conv2d_f32(&input, in_h, in_w, &kernel, k_h, k_w, &mut out_simd);

            for i in 0..out_scalar.len() {
                let diff = (out_scalar[i] - out_simd[i]).abs();
                assert!(
                    diff < 1e-4,
                    "Conv2D mismatch at {}: scalar={}, simd={}, diff={}",
                    i,
                    out_scalar[i],
                    out_simd[i],
                    diff
                );
            }
        }
    }

    #[test]
    fn test_layer_norm_f32_parity_and_alignment() {
        let mut input = AlignedF32([0.0; 64]);
        let mut scalar = AlignedF32([0.0; 64]);
        let mut simd = AlignedF32([0.0; 64]);
        for (index, value) in input.0.iter_mut().enumerate() {
            *value = ((index * 17 + 3) % 101) as f32 * 0.125 - 4.0;
        }
        assert_eq!((&input.0 as *const f32 as usize) % 64, 0);

        layer_norm_f32_scalar(&input.0, &mut scalar.0, 16, 1e-5).unwrap();
        layer_norm_f32(&input.0, &mut simd.0, 16, 1e-5).unwrap();

        for (index, (expected, actual)) in scalar.0.iter().zip(simd.0.iter()).enumerate() {
            let difference = (expected - actual).abs();
            let tolerance = 2e-5 + 2e-5 * expected.abs();
            assert!(
                difference <= tolerance,
                "layer_norm mismatch at {index}: scalar={expected}, optimized={actual}, diff={difference}, tolerance={tolerance}"
            );
        }
        for row in 0..4 {
            let values = &input.0[row * 16..(row + 1) * 16];
            let mean = values.iter().sum::<f32>() / 16.0;
            let variance = values
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f32>()
                / 16.0;
            let inverse_stddev = 1.0 / (variance + 1e-5).sqrt();
            for column in 0..16 {
                let expected = (values[column] - mean) * inverse_stddev;
                let actual = simd.0[row * 16 + column];
                assert!(
                    (expected - actual).abs() <= 2e-5 + 2e-5 * expected.abs(),
                    "layer_norm reference mismatch at row={row}, column={column}"
                );
            }
        }

        assert!(layer_norm_f32(&input.0, &mut simd.0, 0, 1e-5).is_err());
        assert!(layer_norm_f32(&input.0, &mut simd.0, 16, 0.0).is_err());
    }

    #[test]
    fn test_rgba_blend_over_u8_parity_and_alignment() {
        let mut destination = AlignedBytes([0; 64]);
        let mut source = AlignedBytes([0; 64]);
        let mut scalar = AlignedBytes([0; 64]);
        let mut simd = AlignedBytes([0; 64]);

        for pixel in 0..16 {
            let offset = pixel * 4;
            destination.0[offset..offset + 4].copy_from_slice(&[
                (pixel * 11) as u8,
                (pixel * 7) as u8,
                (pixel * 3) as u8,
                (pixel * 13) as u8,
            ]);
            source.0[offset..offset + 4].copy_from_slice(&[
                (255 - pixel * 5) as u8,
                (pixel * 17) as u8,
                (pixel * 19) as u8,
                if pixel == 0 {
                    0
                } else if pixel == 15 {
                    255
                } else {
                    (pixel * 15) as u8
                },
            ]);
        }

        assert_eq!((&source.0 as *const u8 as usize) % 64, 0);

        rgba_blend_over_u8_scalar(&destination.0, &source.0, &mut scalar.0).unwrap();
        rgba_blend_over_u8(&destination.0, &source.0, &mut simd.0).unwrap();
        assert_eq!(scalar.0, simd.0);

        rgba_blend_over_u8_scalar(&destination.0[..36], &source.0[..36], &mut scalar.0[..36])
            .unwrap();
        rgba_blend_over_u8(&destination.0[..36], &source.0[..36], &mut simd.0[..36]).unwrap();
        assert_eq!(scalar.0[..36], simd.0[..36]);

        let mut invalid_output = [0; 3];
        assert!(rgba_blend_over_u8(&[0; 3], &[0; 3], &mut invalid_output).is_err());
    }

    #[test]
    fn test_instrumented_kernel_metrics_match_dispatched_work() {
        let avx2_available = cfg!(all(
            target_arch = "x86_64",
            not(target_os = "none"),
            not(feature = "force-scalar")
        )) && ops::detect_avx2_fma().0;
        let reduction_input = [1.0_f32; 64];
        let (sum, reduction_metrics) = reduce_sum_f32_instrumented(&reduction_input);
        assert_eq!(sum, 64.0);
        assert_eq!(reduction_metrics.items, reduction_input.len());
        assert_eq!(
            reduction_metrics.backend,
            if avx2_available {
                DispatchBackend::Avx2
            } else {
                DispatchBackend::Scalar
            }
        );

        let conv_input = [1.0_f32; 12 * 12];
        let conv_kernel = [1.0_f32; 3 * 3];
        let mut conv_output = [0.0_f32; 10 * 10];
        let conv_metrics =
            conv2d_f32_instrumented(&conv_input, 12, 12, &conv_kernel, 3, 3, &mut conv_output);
        assert_eq!(conv_output, [9.0_f32; 10 * 10]);
        assert_eq!(conv_metrics.items, conv_output.len());
        assert_eq!(
            conv_metrics.backend,
            if avx2_available && ops::detect_avx2_fma().1 {
                DispatchBackend::Avx2
            } else {
                DispatchBackend::Scalar
            }
        );

        let destination = [0_u8; 128];
        let source = [0_u8; 128];
        let mut output = [0_u8; 128];
        let rgba_metrics =
            rgba_blend_over_u8_instrumented(&destination, &source, &mut output).unwrap();
        assert_eq!(rgba_metrics.items, 32);
        assert_eq!(
            rgba_metrics.backend,
            if avx2_available && cfg!(target_feature = "sse2") {
                DispatchBackend::Avx2
            } else {
                DispatchBackend::Scalar
            }
        );
        assert!(reduction_metrics.elapsed_cycles.is_some());
        assert!(conv_metrics.elapsed_cycles.is_some());
        assert!(rgba_metrics.elapsed_cycles.is_some());
    }

    #[cfg(feature = "force-scalar")]
    #[test]
    fn test_force_scalar_feature_disables_simd_dispatch() {
        let backend = SimdBackend::new();
        assert!(!backend.has_avx());
        assert!(!backend.has_avx2());
        assert!(!backend.has_sse());
        assert!(!backend.is_available());
        assert!(!backend.descriptor().is_available);
    }

    #[cfg(feature = "force-scalar")]
    #[test]
    fn test_instrumented_metrics_report_scalar_when_forced() {
        let input = [1.0_f32; 64];
        let (_, reduction) = reduce_sum_f32_instrumented(&input);
        assert_eq!(reduction.backend, DispatchBackend::Scalar);

        let input = [1.0_f32; 12 * 12];
        let kernel = [1.0_f32; 3 * 3];
        let mut output = [0.0_f32; 10 * 10];
        let convolution = conv2d_f32_instrumented(&input, 12, 12, &kernel, 3, 3, &mut output);
        assert_eq!(convolution.backend, DispatchBackend::Scalar);

        let destination = [0_u8; 128];
        let source = [0_u8; 128];
        let mut output = [0_u8; 128];
        let rgba = rgba_blend_over_u8_instrumented(&destination, &source, &mut output).unwrap();
        assert_eq!(rgba.backend, DispatchBackend::Scalar);
    }
}
