import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import Network as net



def generate_otdr_trace(
    fiber_length=2.25,
    events=None,
    max_distance=None,
    sampling_interval=0.01,
    initial_power=3.0,
    noise_floor=-5.0,
    noise_std=0.02,
    end_reflection=2.0
):
    """
    Generates a synthetic OTDR backscatter trace (distance vs optical power in dBm).

    Parameters:
    - fiber_length (float): Physical length of the fiber link in km.
    - events (list of dicts): Optical events along the fiber. Each event can have:
        {'location': float (km), 'loss': float (dB), 'reflection': float (dB, optional)}
    - max_distance (float): Total OTDR trace scan distance in km (defaults to fiber_length * 1.15).
    - sampling_interval (float): Spatial resolution in km (0.01 km = 10 meters).
    - initial_power (float): Launch power at 0 km in dBm.
    - noise_floor (float): Receiver noise floor level in dBm.
    - noise_std (float): Standard deviation of Gaussian detector noise.
    - end_reflection (float): Fresnel reflection peak height at the fiber terminus.

    Returns:
    - distances (np.ndarray): 1D array of distance points in km.
    - powers (np.ndarray): 1D array of optical power points in dBm.
    """
    if events is None:
        events = []

    if max_distance is None:
        max_distance = fiber_length * 1.15

    # 1. Distance grid
    distance_points = int(max_distance / sampling_interval)
    distances = np.arange(0, distance_points + 1) * sampling_interval

    # 2. Baseline Rayleigh attenuation loss
    cumulative_loss = net.Fiber_attenution_per_km * distances
    reflections = np.zeros_like(distances)

    # 3. Inject user-specified events (splices, connectors, bends, splitters)
    for event in events:
        loc = event.get("location", 0.0)
        evt_loss = event.get("loss", 0.0)
        refl = event.get("reflection", 0.0)

        # Permanent insertion loss downstream of event
        if evt_loss > 0:
            cumulative_loss += np.where(distances > loc, evt_loss, 0.0)

        # Localized Fresnel reflection peak (if any)
        if refl > 0:
            is_at_event = np.abs(distances - loc) < sampling_interval
            reflections += np.where(is_at_event, refl, 0.0)

    # 4. End-of-fiber Fresnel reflection spike
    is_at_end = np.abs(distances - fiber_length) < sampling_interval
    reflections += np.where(is_at_end, end_reflection, 0.0)

    # 5. Background detector noise
    noise = np.random.normal(0, noise_std, size=len(distances))

    # 6. Assemble total received backscatter power
    powers = initial_power - cumulative_loss + reflections + noise

    # 7. Beyond fiber end: laser light vanishes into detector noise floor
    powers = np.where(distances > fiber_length, noise_floor + noise, powers)

    return distances, powers


if __name__ == "__main__":
    # Test scenario: 2.25 km fiber with a fusion splice and an optical connector
    sample_events = [
        {"type": "splice", "location": 1.25, "loss": net.loss_per_splice, "reflection": 0.0},
        {"type": "connector", "location": 1.60, "loss": net.loss_per_connector, "reflection": net.reflection_peak}
    ]

    distances, powers = generate_otdr_trace(
        fiber_length=2.25,
        events=sample_events,
        max_distance=2.50
    )

    plt.figure(figsize=(10, 5))
    plt.plot(distances, powers, color='#0066cc', linewidth=1.5, label="OTDR Trace")
    plt.xlabel("Distance (km)")
    plt.ylabel("Backscatter Power (dBm)")
    plt.title("Synthetic GPON OTDR Trace with Events")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.savefig("otdr_trace.png", dpi=150, bbox_inches='tight')
    plt.show()


