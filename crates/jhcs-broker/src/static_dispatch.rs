use jhcs_backend_simd::matmul::{matmul_f32_simd, vector_add_f32_simd};
#[cfg(target_arch = "x86_64")]
use jhcs_backend_simd::ops::detect_avx2_fma;
use jhcs_backend_simd::ops::{
    alpha_blend_rgba_batch_instrumented, conv2d_f32_instrumented, reduce_sum_f32_instrumented,
    rgba_blend_over_u8_instrumented, DispatchBackend, DispatchMetrics,
};
use jhcs_core::error::ComputeError;

pub struct StaticComputeBroker;

impl StaticComputeBroker {
    pub const fn new() -> Self {
        Self
    }

    pub fn preferred_backend(&self) -> DispatchBackend {
        #[cfg(target_arch = "x86_64")]
        {
            if detect_avx2_fma().0 {
                DispatchBackend::Avx2
            } else {
                DispatchBackend::Sse2
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            DispatchBackend::Scalar
        }
    }

    pub fn reduce_sum_f32(&self, input: &[f32]) -> (f32, DispatchMetrics) {
        reduce_sum_f32_instrumented(input)
    }

    pub fn rgba_blend_over_u8(
        &self,
        destination: &[u8],
        source: &[u8],
        output: &mut [u8],
    ) -> Result<DispatchMetrics, ComputeError> {
        rgba_blend_over_u8_instrumented(destination, source, output)
    }

    pub fn alpha_blend_rgba_batch(
        &self,
        destination: &mut [u32],
        source: &[u32],
        len: usize,
    ) -> DispatchMetrics {
        alpha_blend_rgba_batch_instrumented(destination, source, len)
    }

    pub fn conv2d_f32(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        kernel: &[f32],
        k_h: usize,
        k_w: usize,
        output: &mut [f32],
    ) -> DispatchMetrics {
        conv2d_f32_instrumented(input, in_h, in_w, kernel, k_h, k_w, output)
    }

    pub fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<DispatchMetrics, ComputeError> {
        let start = read_tsc();
        matmul_f32_simd(a, b, c, m, k, n)?;
        let end = read_tsc();
        #[cfg(target_arch = "x86_64")]
        let backend = {
            let (has_avx2, has_fma) = detect_avx2_fma();
            if has_avx2 && has_fma && n >= 8 {
                DispatchBackend::Avx2
            } else {
                DispatchBackend::Sse2
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        let backend = DispatchBackend::Scalar;
        Ok(DispatchMetrics {
            backend,
            items: m.saturating_mul(n),
            elapsed_cycles: elapsed_cycles(start, end),
        })
    }

    pub fn vector_add_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) -> Result<DispatchMetrics, ComputeError> {
        let start = read_tsc();
        vector_add_f32_simd(a, b, c)?;
        let end = read_tsc();
        #[cfg(target_arch = "x86_64")]
        let backend = if a.len() >= 32 && detect_avx2_fma().0 {
            DispatchBackend::Avx2
        } else {
            DispatchBackend::Sse2
        };
        #[cfg(not(target_arch = "x86_64"))]
        let backend = DispatchBackend::Scalar;
        Ok(DispatchMetrics {
            backend,
            items: a.len(),
            elapsed_cycles: elapsed_cycles(start, end),
        })
    }
}

#[inline]
fn read_tsc() -> Option<u64> {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: RDTSC is available as an unprivileged instruction on x86_64.
        Some(unsafe { core::arch::x86_64::_rdtsc() })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

#[inline]
fn elapsed_cycles(start: Option<u64>, end: Option<u64>) -> Option<u64> {
    start.zip(end).map(|(start, end)| end.saturating_sub(start))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_broker_dispatches_without_allocating_state() {
        let broker = StaticComputeBroker::new();
        let input = [1.0_f32; 64];
        let (sum, metrics) = broker.reduce_sum_f32(&input);

        assert_eq!(sum, 64.0);
        assert_eq!(metrics.items, 64);
        assert_eq!(
            metrics.backend,
            if detect_avx2_fma().0 {
                DispatchBackend::Avx2
            } else {
                DispatchBackend::Scalar
            }
        );
    }
}
