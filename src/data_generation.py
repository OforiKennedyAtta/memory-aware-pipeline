"""
data_generation.py
==================
Memory-Aware Data Pipeline for Edge AI
---------------------------------------
Module: Synthetic Sensor & User Data Generation

Real-World Context:
    Edge AI systems (IoT sensors, mobile phones, embedded devices) operate
    under strict memory constraints. Before any model inference can happen,
    raw data must be generated, inspected, and understood in terms of its
    memory footprint and structure.

    This module simulates the first stage of that pipeline:
    generating realistic raw data from five real-world edge device categories,
    then exposing the full NumPy array profile (dtype, shape, ndim, size,
    and memory usage) in both default and float32 representations.

    Every run produces a fresh, randomised dataset — mimicking how a live
    edge system would receive a new burst of sensor readings each cycle.

Pipeline Position:
    [data_generation.py]  ──►  transformations.py
                          ──►  memory_analysis.py
                          ──►  validation.py
                          ──►  main.py
"""

import numpy as np
from datetime import datetime


# ─────────────────────────────────────────────
# SECTION 1: CONFIGURATION
# ─────────────────────────────────────────────

# Each device category maps to a number of samples and a feature count.
# These mirror realistic burst sizes for each device type.

DEVICE_CONFIGS = {
    "iot_temperature_sensor": {
        "description": (
            "Industrial IoT sensor recording ambient temperature, humidity, "
            "pressure, vibration, and voltage — typical in factory monitoring."
        ),
        "n_samples": 500,          # one reading per second for ~8 minutes
        "n_features": 5,           # temp, humidity, pressure, vibration, voltage
        "value_range": (0.0, 100.0),
        "default_dtype": np.float64,
    },
    "mobile_phone_accelerometer": {
        "description": (
            "Smartphone motion sensor capturing X, Y, Z acceleration axes "
            "plus gyroscope roll, pitch, yaw — used in activity recognition AI."
        ),
        "n_samples": 1000,         # 100 Hz sensor, 10-second window
        "n_features": 6,           # ax, ay, az, roll, pitch, yaw
        "value_range": (-20.0, 20.0),
        "default_dtype": np.float64,
    },
    "wearable_health_monitor": {
        "description": (
            "Wearable device recording heart rate, SpO2, skin temperature, "
            "EDA (electrodermal activity), and step count — feeds a health AI."
        ),
        "n_samples": 300,          # 1 reading per 0.2s over 1 minute
        "n_features": 5,           # HR, SpO2, skin_temp, EDA, steps
        "value_range": (0.0, 200.0),
        "default_dtype": np.float64,
    },
    "embedded_vision_system": {
        "description": (
            "Microcontroller-attached camera capturing flattened 8x8 pixel "
            "grayscale patches — as used in tiny object detection models."
        ),
        "n_samples": 200,          # 200 image patches per inference batch
        "n_features": 64,          # 8x8 pixels, flattened
        "value_range": (0.0, 255.0),
        "default_dtype": np.float64,
    },
    "autonomous_vehicle_lidar": {
        "description": (
            "LiDAR point cloud slice: distance, azimuth, elevation, "
            "intensity, and return number — feeds obstacle detection AI."
        ),
        "n_samples": 2000,         # 2000 LiDAR points per scan slice
        "n_features": 5,           # dist, azimuth, elev, intensity, return_n
        "value_range": (0.0, 300.0),
        "default_dtype": np.float64,
    },
}


# ─────────────────────────────────────────────
# SECTION 2: CORE GENERATION FUNCTION
# ─────────────────────────────────────────────

def generate_raw_data(device_key: str, seed: int | None = None) -> dict:
    """
    Generate a fresh batch of synthetic raw sensor data for a given device.

    Each call uses a different random seed (based on current timestamp) unless
    a fixed seed is provided — ensuring every run produces new data.

    Parameters
    ----------
    device_key : str
        One of the keys defined in DEVICE_CONFIGS.
    seed : int or None
        If None, a time-derived seed is used so data changes every run.
        Pass an integer to fix the seed for reproducibility.

    Returns
    -------
    dict with keys:
        - "device_key"      : str
        - "description"     : str
        - "default_array"   : np.ndarray  (original dtype, e.g. float64)
        - "float32_array"   : np.ndarray  (cast to float32)
        - "seed_used"       : int
    """
    if device_key not in DEVICE_CONFIGS:
        raise ValueError(
            f"Unknown device_key '{device_key}'. "
            f"Valid options: {list(DEVICE_CONFIGS.keys())}"
        )

    config = DEVICE_CONFIGS[device_key]

    # Derive a unique seed from the current time if none supplied.
    # This guarantees fresh data on every run — simulating a live data stream.
    if seed is None:
        seed = int(datetime.now().timestamp() * 1000) % (2**31)

    rng = np.random.default_rng(seed)

    low, high = config["value_range"]
    n_samples  = config["n_samples"]
    n_features = config["n_features"]
    dtype      = config["default_dtype"]

    # Generate raw array in the device's native dtype
    raw = rng.uniform(low, high, size=(n_samples, n_features)).astype(dtype)

    # Cast to float32 — the standard dtype for on-device AI inference
    float32_version = raw.astype(np.float32)

    return {
        "device_key"    : device_key,
        "description"   : config["description"],
        "default_array" : raw,
        "float32_array" : float32_version,
        "seed_used"     : seed,
    }


# ─────────────────────────────────────────────
# SECTION 3: ARRAY PROFILE INSPECTOR
# ─────────────────────────────────────────────

def inspect_array(array: np.ndarray, label: str) -> dict:
    """
    Extract and return the full structural and memory profile of a NumPy array.

    This is what an AI engineer checks before passing data downstream:
    shape, dimensions, total elements, dtype, and exact memory footprint.

    Parameters
    ----------
    array : np.ndarray
        The array to inspect.
    label : str
        A human-readable name for display purposes.

    Returns
    -------
    dict with keys:
        label, dtype, shape, ndim, size, itemsize, total_bytes, total_kb, total_mb
    """
    total_bytes = array.nbytes
    return {
        "label"       : label,
        "dtype"       : str(array.dtype),
        "shape"       : array.shape,
        "ndim"        : array.ndim,
        "size"        : array.size,          # total number of elements
        "itemsize"    : array.itemsize,      # bytes per single element
        "total_bytes" : total_bytes,
        "total_kb"    : round(total_bytes / 1024, 4),
        "total_mb"    : round(total_bytes / (1024 ** 2), 6),
    }


# ─────────────────────────────────────────────
# SECTION 4: DISPLAY FUNCTIONS
# ─────────────────────────────────────────────

def _separator(char: str = "─", width: int = 60) -> str:
    return char * width


def print_array_profile(profile: dict) -> None:
    """Print a formatted array profile to stdout."""
    print(f"\n  Label      : {profile['label']}")
    print(f"  dtype      : {profile['dtype']}")
    print(f"  shape      : {profile['shape']}")
    print(f"  ndim       : {profile['ndim']}")
    print(f"  size       : {profile['size']:,}  elements")
    print(f"  itemsize   : {profile['itemsize']} bytes per element")
    print(f"  total_bytes: {profile['total_bytes']:,} bytes")
    print(f"  total_kb   : {profile['total_kb']:,.4f} KB")
    print(f"  total_mb   : {profile['total_mb']:,.6f} MB")


def print_memory_comparison(default_profile: dict, float32_profile: dict) -> None:
    """Print a side-by-side memory comparison between two array profiles."""
    saved_bytes   = default_profile["total_bytes"] - float32_profile["total_bytes"]
    saved_kb      = default_profile["total_kb"]    - float32_profile["total_kb"]
    if default_profile["total_bytes"] > 0:
        pct_saved = (saved_bytes / default_profile["total_bytes"]) * 100
    else:
        pct_saved = 0.0

    print(f"\n  {'':30}  {'Default':>12}  {'float32':>12}")
    print(f"  {'dtype':<30}  {default_profile['dtype']:>12}  {float32_profile['dtype']:>12}")
    print(f"  {'bytes per element':<30}  {default_profile['itemsize']:>12}  {float32_profile['itemsize']:>12}")
    print(f"  {'total bytes':<30}  {default_profile['total_bytes']:>12,}  {float32_profile['total_bytes']:>12,}")
    print(f"  {'total KB':<30}  {default_profile['total_kb']:>12.4f}  {float32_profile['total_kb']:>12.4f}")
    print(f"\n  Memory saved by float32 conversion:")
    print(f"    {saved_bytes:,} bytes  |  {saved_kb:.4f} KB  |  {pct_saved:.1f}% reduction")


def print_sample_values(array: np.ndarray, n_rows: int = 3) -> None:
    """Print the first n_rows of an array to give a feel for the data."""
    print(f"\n  First {n_rows} rows (of {array.shape[0]:,}):")
    for i in range(min(n_rows, array.shape[0])):
        row_str = "  [" + "  ".join(f"{v:9.4f}" for v in array[i]) + "  ]"
        print(row_str)


# ─────────────────────────────────────────────
# SECTION 5: FULL DEVICE REPORT
# ─────────────────────────────────────────────

def run_device_report(device_key: str, seed: int | None = None) -> dict:
    """
    Generate data for one device and print its full profile report.

    This is the main entry point for understanding one device's data:
    raw structure, default dtype profile, float32 profile, and memory delta.

    Parameters
    ----------
    device_key : str
    seed : int or None

    Returns
    -------
    dict containing the raw result from generate_raw_data()
    plus "default_profile" and "float32_profile" keys.
    """
    result = generate_raw_data(device_key, seed=seed)

    default_profile = inspect_array(result["default_array"], label="Default (float64)")
    float32_profile = inspect_array(result["float32_array"], label="float32")

    print(_separator("═"))
    print(f"  DEVICE  : {device_key}")
    print(f"  {result['description']}")
    print(f"  Seed used: {result['seed_used']}  (changes every run — fresh data each time)")
    print(_separator())

    print("\n  ── DEFAULT DTYPE ARRAY ──")
    print_array_profile(default_profile)

    print("\n  ── FLOAT32 ARRAY ──")
    print_array_profile(float32_profile)

    print("\n  ── MEMORY COMPARISON ──")
    print_memory_comparison(default_profile, float32_profile)

    print("\n  ── SAMPLE DATA (default dtype) ──")
    print_sample_values(result["default_array"])

    result["default_profile"] = default_profile
    result["float32_profile"] = float32_profile
    return result


# ─────────────────────────────────────────────
# SECTION 6: ALL-DEVICES SUMMARY TABLE
# ─────────────────────────────────────────────

def print_summary_table(all_results: list[dict]) -> None:
    """
    Print a compact summary table across all device types.

    Shows shape, default memory, float32 memory, and savings
    in a single glance — useful for quickly comparing devices.
    """
    print("\n")
    print(_separator("═"))
    print("  SUMMARY TABLE — All Devices")
    print(_separator())
    header = (
        f"  {'Device':<35} {'Shape':>14} "
        f"{'Default KB':>12} {'float32 KB':>12} {'Saved %':>9}"
    )
    print(header)
    print(_separator())

    for r in all_results:
        dp = r["default_profile"]
        fp = r["float32_profile"]
        pct = ((dp["total_bytes"] - fp["total_bytes"]) / dp["total_bytes"]) * 100
        shape_str = f"{dp['shape'][0]}×{dp['shape'][1]}"
        print(
            f"  {r['device_key']:<35} {shape_str:>14} "
            f"{dp['total_kb']:>12.2f} {fp['total_kb']:>12.2f} {pct:>8.1f}%"
        )

    print(_separator("═"))


# ─────────────────────────────────────────────
# SECTION 7: MAIN ENTRY POINT
# ─────────────────────────────────────────────

def main() -> list[dict]:
    """
    Run the data generation stage for all five device categories.

    No fixed seed is passed — every execution generates a fresh dataset,
    simulating a new burst of live sensor readings arriving at the pipeline.

    Returns
    -------
    List of result dicts, one per device.
    """
    print("\n")
    print(_separator("═", 60))
    print("  MEMORY-AWARE DATA PIPELINE — Stage 1: Data Generation")
    print("  Edge AI Device Simulation")
    print(_separator("═", 60))
    print(f"  Run timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  Fresh random data is generated on every run.\n")

    all_results = []
    for device_key in DEVICE_CONFIGS:
        result = run_device_report(device_key)   # no fixed seed = fresh data
        all_results.append(result)
        print()

    print_summary_table(all_results)

    print("\n  Data generation complete.")
    print("  Arrays are ready to be passed to transformations.py.\n")

    return all_results


if __name__ == "__main__":
    main()