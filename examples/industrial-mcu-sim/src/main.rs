use jhcs_backend_cpu::CpuBackend;
use jhcs_core::task::TaskId;

/// Deterministic no-heap industrial MCU/RTOS control loop simulator.
/// Models an Arduino/ARM/RTOS-class controller: fixed-size static buffers,
/// periodic sensor sampling, scalar FIR filter via `execute_dot_product`,
/// actuator output, and deterministic fault recovery.
const WINDOW: usize = 8;
const SETPOINT: f32 = 50.0;
const FAULT_THRESHOLD: f32 = 95.0;

fn main() {
    let cpu = CpuBackend::new();
    let mut sensor_ring = [48.0f32, 49.0, 50.0, 51.0, 50.0, 49.5, 50.5, 50.0];
    let weights = [1.0f32 / (WINDOW as f32); WINDOW];
    let mut safe_mode_recoveries: u32 = 0;

    println!("=== Industrial MCU/RTOS Deterministic Control Loop (no-heap) ===");
    for tick in 0..12usize {
        // Inject transient sensor spike at tick 6 to test deterministic fault recovery
        let raw_sample = if tick == 6 {
            120.0
        } else {
            49.0 + (tick % 3) as f32
        };
        sensor_ring[tick % WINDOW] = raw_sample;

        let mut avg = 0.0f32;
        let _ = cpu.execute_dot_product(TaskId::new(tick as u64), &sensor_ring, &weights, &mut avg);

        if raw_sample > FAULT_THRESHOLD {
            safe_mode_recoveries += 1;
            sensor_ring[tick % WINDOW] = SETPOINT;
            println!(
                "tick={:02} raw={:6.2} avg={:6.2} -> FAULT_CLAMP actuator=0.00 (recoveries={})",
                tick, raw_sample, avg, safe_mode_recoveries
            );
        } else {
            let error = SETPOINT - avg;
            let actuator = (error * 0.5).clamp(-10.0, 10.0);
            println!(
                "tick={:02} raw={:6.2} avg={:6.2} -> OK actuator={:+.2}",
                tick, raw_sample, avg, actuator
            );
        }
    }
}
