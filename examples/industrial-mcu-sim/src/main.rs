use jhcs_broker::StaticComputeBroker;
use jhcs_platform_mcu::{
    encode_sample_frame, fir_weighted_sum, SafetyMode, TickGuard, MAX_FRAME_LEN, MAX_SAMPLES,
};

const WINDOW: usize = MAX_SAMPLES;
const SETPOINT: f32 = 50.0;

fn main() {
    let broker = StaticComputeBroker::new();
    let samples = [48.0f32, 49.0, 50.0, 51.0, 50.0, 49.5, 50.5, 50.0];
    let weights = [1.0f32 / WINDOW as f32; WINDOW];
    let mut products = [0.0f32; WINDOW];
    let mut guard = TickGuard::new(0, 95, 0, 200, 2).expect("valid simulator safety configuration");
    let mut frame = [0u8; MAX_FRAME_LEN];

    println!("=== Industrial MCU/RTOS deterministic no-heap loop ===");
    for tick in 0..12u16 {
        let raw_sample = if tick == 6 {
            120
        } else {
            49 + (tick % 3) as i16
        };
        let mut tick_samples = samples;
        tick_samples[tick as usize % WINDOW] = raw_sample as f32;
        let (average, reference, metrics) =
            fir_weighted_sum(&broker, &tick_samples, &weights, &mut products);
        let requested = ((SETPOINT - average) * 50.0).clamp(-1000.0, 1000.0) as i16;
        let start_cycles = tick as u64 * 1000;
        guard.begin_tick(start_cycles);
        let elapsed_cycles = if tick == 9 { 250 } else { 100 };
        let outcome = guard.finish_tick(start_cycles + elapsed_cycles, raw_sample, requested);
        let frame_flags = u8::from(matches!(outcome.mode, SafetyMode::FaultClamp(_)));
        let frame_len =
            encode_sample_frame(tick, frame_flags, &[raw_sample, average as i16], &mut frame)
                .expect("two samples fit the static frame");

        if let Some(fault) = outcome.fault {
            println!(
                "tick={tick:02} fault={fault:?} actuator={} frame_bytes={frame_len} backend={} parity={}",
                outcome.actuator,
                metrics.backend.as_str(),
                (average - reference).abs() <= 0.0001
            );
        } else {
            println!(
                "tick={tick:02} raw={raw_sample} avg={average:.2} actuator={} frame_bytes={frame_len} backend={} parity={} recovered={}",
                outcome.actuator,
                metrics.backend.as_str(),
                (average - reference).abs() <= 0.0001,
                outcome.recovered
            );
        }
    }
}
