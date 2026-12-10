#![no_std]

use jhcs_backend_simd::ops::{reduce_sum_f32_scalar, DispatchMetrics};
use jhcs_broker::StaticComputeBroker;

pub const FRAME_MAGIC: [u8; 2] = *b"JH";
pub const FRAME_VERSION: u8 = 1;
pub const MAX_SAMPLES: usize = 8;
pub const FRAME_HEADER_LEN: usize = 7;
pub const FRAME_CRC_LEN: usize = 2;
pub const MAX_FRAME_LEN: usize = FRAME_HEADER_LEN + MAX_SAMPLES * 2 + FRAME_CRC_LEN;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    TooManySamples,
    InvalidLength,
    InvalidMagic,
    UnsupportedVersion,
    InvalidCrc,
    SampleIndexOutOfBounds,
}

pub struct SampleFrame<'a> {
    pub tick: u16,
    pub flags: u8,
    sample_bytes: &'a [u8],
    sample_count: usize,
}

impl SampleFrame<'_> {
    pub const fn sample_count(&self) -> usize {
        self.sample_count
    }

    pub fn sample(&self, index: usize) -> Result<i16, FrameError> {
        if index >= self.sample_count {
            return Err(FrameError::SampleIndexOutOfBounds);
        }
        let offset = index * 2;
        Ok(i16::from_le_bytes([
            self.sample_bytes[offset],
            self.sample_bytes[offset + 1],
        ]))
    }
}

pub fn encode_sample_frame(
    tick: u16,
    flags: u8,
    samples: &[i16],
    output: &mut [u8; MAX_FRAME_LEN],
) -> Result<usize, FrameError> {
    if samples.len() > MAX_SAMPLES {
        return Err(FrameError::TooManySamples);
    }

    output[0..2].copy_from_slice(&FRAME_MAGIC);
    output[2] = FRAME_VERSION;
    output[3] = flags;
    output[4..6].copy_from_slice(&tick.to_le_bytes());
    output[6] = samples.len() as u8;

    let payload_end = FRAME_HEADER_LEN + samples.len() * 2;
    for (index, sample) in samples.iter().enumerate() {
        let offset = FRAME_HEADER_LEN + index * 2;
        output[offset..offset + 2].copy_from_slice(&sample.to_le_bytes());
    }

    let crc = crc16_ccitt(&output[..payload_end]);
    output[payload_end..payload_end + FRAME_CRC_LEN].copy_from_slice(&crc.to_le_bytes());
    Ok(payload_end + FRAME_CRC_LEN)
}

pub fn decode_sample_frame(bytes: &[u8]) -> Result<SampleFrame<'_>, FrameError> {
    if bytes.len() < FRAME_HEADER_LEN + FRAME_CRC_LEN {
        return Err(FrameError::InvalidLength);
    }
    if bytes[0..2] != FRAME_MAGIC {
        return Err(FrameError::InvalidMagic);
    }
    if bytes[2] != FRAME_VERSION {
        return Err(FrameError::UnsupportedVersion);
    }

    let sample_count = bytes[6] as usize;
    if sample_count > MAX_SAMPLES {
        return Err(FrameError::TooManySamples);
    }
    let payload_end = FRAME_HEADER_LEN + sample_count * 2;
    let expected_len = payload_end + FRAME_CRC_LEN;
    if bytes.len() != expected_len {
        return Err(FrameError::InvalidLength);
    }

    let expected_crc = u16::from_le_bytes([bytes[payload_end], bytes[payload_end + 1]]);
    if crc16_ccitt(&bytes[..payload_end]) != expected_crc {
        return Err(FrameError::InvalidCrc);
    }

    Ok(SampleFrame {
        tick: u16::from_le_bytes([bytes[4], bytes[5]]),
        flags: bytes[3],
        sample_bytes: &bytes[FRAME_HEADER_LEN..payload_end],
        sample_count,
    })
}

pub fn crc16_ccitt(bytes: &[u8]) -> u16 {
    let mut crc = 0xFFFFu16;
    for byte in bytes {
        crc ^= (*byte as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    crc
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TickFault {
    DeadlineExceeded,
    SampleOutOfRange,
    WatchdogNotArmed,
    ClockMovedBackwards,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetyMode {
    Healthy,
    FaultClamp(TickFault),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickOutcome {
    pub mode: SafetyMode,
    pub actuator: i16,
    pub elapsed_cycles: u64,
    pub fault: Option<TickFault>,
    pub recovered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetyConfigError {
    InvalidSampleRange,
    ZeroCycleBudget,
    ZeroRecoveryTicks,
}

pub struct TickGuard {
    minimum_sample: i16,
    maximum_sample: i16,
    safe_actuator: i16,
    cycle_budget: u64,
    recovery_ticks: u8,
    started_at: Option<u64>,
    valid_ticks: u8,
    mode: SafetyMode,
    fault_count: u32,
}

impl TickGuard {
    pub fn new(
        minimum_sample: i16,
        maximum_sample: i16,
        safe_actuator: i16,
        cycle_budget: u64,
        recovery_ticks: u8,
    ) -> Result<Self, SafetyConfigError> {
        if minimum_sample > maximum_sample {
            return Err(SafetyConfigError::InvalidSampleRange);
        }
        if cycle_budget == 0 {
            return Err(SafetyConfigError::ZeroCycleBudget);
        }
        if recovery_ticks == 0 {
            return Err(SafetyConfigError::ZeroRecoveryTicks);
        }
        Ok(Self {
            minimum_sample,
            maximum_sample,
            safe_actuator,
            cycle_budget,
            recovery_ticks,
            started_at: None,
            valid_ticks: 0,
            mode: SafetyMode::Healthy,
            fault_count: 0,
        })
    }

    pub const fn mode(&self) -> SafetyMode {
        self.mode
    }

    pub const fn fault_count(&self) -> u32 {
        self.fault_count
    }

    pub fn begin_tick(&mut self, start_cycles: u64) {
        self.started_at = Some(start_cycles);
    }

    pub fn finish_tick(
        &mut self,
        end_cycles: u64,
        sample: i16,
        requested_actuator: i16,
    ) -> TickOutcome {
        let start_cycles = match self.started_at.take() {
            Some(start) => start,
            None => return self.enter_fault(TickFault::WatchdogNotArmed, 0),
        };
        let elapsed_cycles = match end_cycles.checked_sub(start_cycles) {
            Some(elapsed) => elapsed,
            None => return self.enter_fault(TickFault::ClockMovedBackwards, 0),
        };
        if elapsed_cycles > self.cycle_budget {
            return self.enter_fault(TickFault::DeadlineExceeded, elapsed_cycles);
        }
        if sample < self.minimum_sample || sample > self.maximum_sample {
            return self.enter_fault(TickFault::SampleOutOfRange, elapsed_cycles);
        }

        if matches!(self.mode, SafetyMode::FaultClamp(_)) {
            self.valid_ticks = self.valid_ticks.saturating_add(1);
            if self.valid_ticks < self.recovery_ticks {
                return TickOutcome {
                    mode: self.mode,
                    actuator: self.safe_actuator,
                    elapsed_cycles,
                    fault: None,
                    recovered: false,
                };
            }
            self.mode = SafetyMode::Healthy;
            self.valid_ticks = 0;
            return TickOutcome {
                mode: self.mode,
                actuator: requested_actuator,
                elapsed_cycles,
                fault: None,
                recovered: true,
            };
        }

        TickOutcome {
            mode: self.mode,
            actuator: requested_actuator,
            elapsed_cycles,
            fault: None,
            recovered: false,
        }
    }

    fn enter_fault(&mut self, fault: TickFault, elapsed_cycles: u64) -> TickOutcome {
        if self.mode == SafetyMode::Healthy {
            self.fault_count = self.fault_count.saturating_add(1);
        }
        self.mode = SafetyMode::FaultClamp(fault);
        self.valid_ticks = 0;
        TickOutcome {
            mode: self.mode,
            actuator: self.safe_actuator,
            elapsed_cycles,
            fault: Some(fault),
            recovered: false,
        }
    }
}

pub fn fir_weighted_sum(
    broker: &StaticComputeBroker,
    samples: &[f32; MAX_SAMPLES],
    coefficients: &[f32; MAX_SAMPLES],
    products: &mut [f32; MAX_SAMPLES],
) -> (f32, f32, DispatchMetrics) {
    for index in 0..MAX_SAMPLES {
        products[index] = samples[index] * coefficients[index];
    }
    let (dispatched, metrics) = broker.reduce_sum_f32(products);
    let scalar_reference = reduce_sum_f32_scalar(products);
    (dispatched, scalar_reference, metrics)
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;
    use jhcs_backend_simd::ops::DispatchBackend;

    #[test]
    fn frame_round_trip_and_crc_rejection() {
        assert_eq!(crc16_ccitt(b"123456789"), 0x29B1);

        let mut bytes = [0; MAX_FRAME_LEN];
        let length = encode_sample_frame(42, 3, &[-12, 0, 2048], &mut bytes).unwrap();
        assert_eq!(length, 15);
        let frame = decode_sample_frame(&bytes[..length]).unwrap();
        assert_eq!(frame.tick, 42);
        assert_eq!(frame.flags, 3);
        assert_eq!(frame.sample_count(), 3);
        assert_eq!(frame.sample(0), Ok(-12));
        assert_eq!(frame.sample(2), Ok(2048));
        assert_eq!(frame.sample(3), Err(FrameError::SampleIndexOutOfBounds));

        bytes[FRAME_HEADER_LEN] ^= 1;
        assert_eq!(
            decode_sample_frame(&bytes[..length]).err(),
            Some(FrameError::InvalidCrc)
        );
    }

    #[test]
    fn frame_rejects_bad_lengths_and_sample_counts() {
        let mut bytes = [0; MAX_FRAME_LEN];
        assert_eq!(
            encode_sample_frame(0, 0, &[0; MAX_SAMPLES + 1], &mut bytes),
            Err(FrameError::TooManySamples)
        );

        let length = encode_sample_frame(1, 0, &[1], &mut bytes).unwrap();
        assert_eq!(
            decode_sample_frame(&bytes[..length - 1]).err(),
            Some(FrameError::InvalidLength)
        );
        bytes[6] = (MAX_SAMPLES + 1) as u8;
        assert_eq!(
            decode_sample_frame(&bytes[..length]).err(),
            Some(FrameError::TooManySamples)
        );
    }

    #[test]
    fn watchdog_clamps_on_deadline_and_recovers_after_valid_ticks() {
        let mut guard = TickGuard::new(0, 100, 0, 10, 2).unwrap();
        guard.begin_tick(100);
        let overrun = guard.finish_tick(111, 50, 25);
        assert_eq!(overrun.fault, Some(TickFault::DeadlineExceeded));
        assert_eq!(overrun.actuator, 0);

        guard.begin_tick(200);
        let first_good = guard.finish_tick(205, 50, 25);
        assert_eq!(
            first_good.mode,
            SafetyMode::FaultClamp(TickFault::DeadlineExceeded)
        );
        assert_eq!(first_good.actuator, 0);
        assert!(!first_good.recovered);

        guard.begin_tick(210);
        let recovered = guard.finish_tick(215, 50, 25);
        assert_eq!(recovered.mode, SafetyMode::Healthy);
        assert_eq!(recovered.actuator, 25);
        assert!(recovered.recovered);
        assert_eq!(guard.fault_count(), 1);
    }

    #[test]
    fn out_of_range_sample_clamps_without_a_heap_buffer() {
        let mut guard = TickGuard::new(0, 100, -1, 100, 1).unwrap();
        guard.begin_tick(10);
        let fault = guard.finish_tick(15, 101, 20);
        assert_eq!(
            fault.mode,
            SafetyMode::FaultClamp(TickFault::SampleOutOfRange)
        );
        assert_eq!(fault.actuator, -1);

        guard.begin_tick(20);
        let recovered = guard.finish_tick(25, 50, 20);
        assert_eq!(recovered.mode, SafetyMode::Healthy);
        assert!(recovered.recovered);
    }

    #[test]
    fn unarmed_or_backwards_clock_clamps_deterministically() {
        let mut guard = TickGuard::new(0, 100, 0, 100, 1).unwrap();
        assert_eq!(
            guard.finish_tick(10, 50, 10).fault,
            Some(TickFault::WatchdogNotArmed)
        );

        guard.begin_tick(20);
        assert_eq!(
            guard.finish_tick(19, 50, 10).fault,
            Some(TickFault::ClockMovedBackwards)
        );
    }

    #[test]
    fn fir_matches_scalar_reference_and_static_dispatch() {
        let broker = StaticComputeBroker::new();
        let samples = [48.0, 49.0, 50.0, 51.0, 50.0, 49.5, 50.5, 50.0];
        let weights = [1.0 / MAX_SAMPLES as f32; MAX_SAMPLES];
        let mut products = [0.0; MAX_SAMPLES];
        let (dispatched, scalar, metrics) =
            fir_weighted_sum(&broker, &samples, &weights, &mut products);

        assert!((dispatched - scalar).abs() <= 0.0001);
        assert_eq!(metrics.items, MAX_SAMPLES);
        assert_eq!(metrics.backend, DispatchBackend::Scalar);
    }
}
