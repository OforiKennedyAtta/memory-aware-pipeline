"""
transformations.py
==================
Memory-Aware Data Pipeline for Edge AI
---------------------------------------
Module: Array Transformations

Real-World Context:
    Raw sensor data arriving from edge devices cannot be fed directly into
    an AI model. Every model expects its input in a specific structure:
    values scaled to a fixed range, arrays shaped to match the model's
    input layer, and data types compact enough to fit in device memory.

    This module performs three core transformations that appear in virtually
    every real-world edge AI pipeline:

    1. Normalization  — scale raw values into the range [0.0, 1.0]
                        so the model treats all features equally regardless
                        of their original measurement units or magnitudes.

    2. Reshaping      — reorganise the flat 2D array into the exact shape
                        the model's input layer expects, without copying
                        or modifying any values.

    3. Quantization   — convert float32 values into int8 integers,
                        reducing memory by 75% at the cost of a small,
                        bounded precision loss. This is the single most
                        impactful memory optimisation in edge AI deployment.

    Each transformation records a before/after memory snapshot so the
    pipeline can track exactly how much memory each step costs or saves.

Pipeline Position:
    data_generation.py  ──►  [transformations.py]  ──►  memory_analysis.py
                                                    ──►  validation.py
                                                    ──►  main.py

Input:
    A float32 NumPy array of shape (n_samples, n_features) produced by
    data_generation.generate_raw_data().

Output:
    A dict per transformation containing the transformed array, its shape,
    dtype, memory profile, and the parameters used — so validation.py and
    memory_analysis.py can inspect every step.

"""

import numpy as np
from datetime import datetime


# ─────────────────────────────────────────────
# SECTION 1: MEMORY SNAPSHOT UTILITY
# ─────────────────────────────────────────────

def _memory_snapshot(array: np.ndarray, label: str) -> dict:
    """
    Capture the memory footprint of an array at a specific pipeline stage.

    Called before and after each transformation to produce a measurable
    record of memory change — the core concern of this pipeline.

    Parameters
    ----------
    array : np.ndarray
    label : str

    Returns
    -------
    dict with dtype, shape, total_bytes, total_kb, total_mb
    """
    total_bytes = array.nbytes
    return {
        "label"       : label,
        "dtype"       : str(array.dtype),
        "shape"       : array.shape,
        "total_bytes" : total_bytes,
        "total_kb"    : round(total_bytes / 1024, 4),
        "total_mb"    : round(total_bytes / (1024 ** 2), 6),
    }


# ─────────────────────────────────────────────
# SECTION 2: TRANSFORMATION 1 — NORMALIZATION
# ─────────────────────────────────────────────

def normalize(array: np.ndarray) -> dict:
    """
    Scale every feature column into the range [0.0, 1.0].

    Real-World Reason:
        A sensor array might contain temperature values in column 0
        (range: 0–100) and voltage values in column 4 (range: 0–5).
        Without normalization, the model treats the temperature column
        as 20× more important simply because its numbers are larger.
        Normalization removes that false weighting by putting every
        feature on the same scale.

    Method: Min-Max Normalization per feature column.

        normalized = (value - column_min) / (column_max - column_min)

        Result: every value in every column falls between 0.0 and 1.0.
        The column minimum becomes exactly 0.0.
        The column maximum becomes exactly 1.0.
        All values in between are proportionally scaled.

    Edge Case Handling:
        If a column has zero variance (all values identical), the
        denominator is 0. Division by zero would produce NaN across
        the entire column. This function detects that condition and
        replaces those columns with 0.0 — a safe, defined value.

    Parameters
    ----------
    array : np.ndarray
        float32 array of shape (n_samples, n_features).
        Raw sensor values in their original measurement units.

    Returns
    -------
    dict with keys:
        - "output"        : np.ndarray — normalized array, float32
        - "before"        : dict — memory snapshot before transformation
        - "after"         : dict — memory snapshot after transformation
        - "col_min"       : np.ndarray — per-column minimum values used
        - "col_max"       : np.ndarray — per-column maximum values used
        - "transformation": str — name of this transformation
    """
    before = _memory_snapshot(array, label="normalize: input")

    # Compute min and max across rows (axis=0) → one value per column
    col_min = array.min(axis=0)   # shape: (n_features,)
    col_max = array.max(axis=0)   # shape: (n_features,)

    col_range = col_max - col_min  # shape: (n_features,)

    # Allocate output array — same shape and dtype as input.
    # np.empty() is correct here: every element is written by the
    # division below before any element is read.
    output = np.empty(array.shape, dtype=np.float32)

    # Broadcast subtraction and division across all rows simultaneously.
    # NumPy applies col_min and col_range to every row without a Python loop.
    output[:] = (array - col_min) / np.where(col_range == 0, 1.0, col_range)

    # Zero out any column that had zero variance (constant feature).
    # Those columns produced meaningless values due to the forced denominator.
    zero_variance_cols = col_range == 0
    if zero_variance_cols.any():
        output[:, zero_variance_cols] = 0.0

    # Clip to [0.0, 1.0] to correct any floating point rounding errors
    # that might produce values like 1.0000001 or -0.0000001.
    np.clip(output, 0.0, 1.0, out=output)

    after = _memory_snapshot(output, label="normalize: output")

    return {
        "transformation" : "normalize",
        "output"         : output,
        "before"         : before,
        "after"          : after,
        "col_min"        : col_min,
        "col_max"        : col_max,
    }


# ─────────────────────────────────────────────
# SECTION 3: TRANSFORMATION 2 — RESHAPING
# ─────────────────────────────────────────────

def reshape(array: np.ndarray, target_shape: tuple) -> dict:
    """
    Reorganise the array into a new shape without copying or altering values.

    Real-World Reason:
        A neural network's input layer is defined by a fixed shape.
        A convolutional model processing image patches might require
        input of shape (batch, height, width) — not (n_samples, n_features).
        A time-series model might require (batch, timesteps, features).
        The data values are correct. Only the structure needs to change.

    How NumPy Reshaping Works:
        NumPy stores array data as a flat sequence of bytes in memory.
        The shape is metadata — a description of how to interpret those bytes
        as rows and columns. Reshaping changes that metadata without
        moving or copying the underlying bytes.

        This means reshape is a near-zero-cost operation regardless of
        array size. A 2,000 × 5 array reshaped to 200 × 50 still occupies
        exactly the same bytes in the same memory location.

    Constraint:
        The total number of elements must be identical before and after.
        (n_samples × n_features) must equal the product of all dimensions
        in target_shape. If not, the reshape is mathematically impossible
        and this function raises a clear error before NumPy does.

    Parameters
    ----------
    array : np.ndarray
        Input array of any shape.
    target_shape : tuple
        The desired output shape. Must satisfy:
        np.prod(target_shape) == array.size

    Returns
    -------
    dict with keys:
        - "output"         : np.ndarray — reshaped view of the input
        - "before"         : dict — memory snapshot before
        - "after"          : dict — memory snapshot after
        - "original_shape" : tuple
        - "target_shape"   : tuple
        - "transformation" : str
    """
    before = _memory_snapshot(array, label="reshape: input")

    # Validate before attempting — produce a human-readable error
    # rather than letting NumPy raise a cryptic internal exception.
    original_size  = array.size
    target_size    = int(np.prod(target_shape))

    if original_size != target_size:
        raise ValueError(
            f"reshape: cannot reshape array of size {original_size:,} "
            f"(shape {array.shape}) into shape {target_shape} "
            f"(size {target_size:,}). "
            f"Total elements must be identical."
        )

    # np.reshape returns a view when possible — no data is copied.
    # The array's bytes stay in place; only the shape metadata changes.
    output = array.reshape(target_shape)

    after = _memory_snapshot(output, label="reshape: output")

    return {
        "transformation" : "reshape",
        "output"         : output,
        "before"         : before,
        "after"          : after,
        "original_shape" : array.shape,
        "target_shape"   : output.shape,
    }


# ─────────────────────────────────────────────
# SECTION 4: TRANSFORMATION 3 — QUANTIZATION
# ─────────────────────────────────────────────

def quantize(array: np.ndarray) -> dict:
    """
    Convert a normalized float32 array into int8 by scaling to [-127, 127].

    Real-World Reason:
        float32 uses 4 bytes per value.
        int8 uses 1 byte per value.
        Quantization reduces array memory by exactly 75%.

        On a device with 256 KB of RAM, this difference determines
        whether the model fits in memory at all. This is not a minor
        optimisation — it is frequently the difference between deployment
        being possible or impossible.

        Modern edge AI hardware (Google Coral, ARM Cortex-M, ESP32-S3)
        has dedicated integer arithmetic units that execute int8 operations
        faster than float32 operations. Quantization therefore saves both
        memory and inference time simultaneously.

    How Quantization Works:
        The input array contains float32 values in the range [0.0, 1.0]
        (produced by normalize()). int8 can represent integers from
        -128 to 127. This function maps [0.0, 1.0] → [0, 127]:

            quantized = round(value × 127)

        To recover the approximate original float value (dequantization):

            recovered = quantized / 127.0

        The precision loss is bounded and predictable:
            maximum error = 0.5 / 127 ≈ 0.004

        For most AI inference tasks, this level of precision loss has
        negligible impact on model accuracy.

    Precondition:
        Input array must be normalized to [0.0, 1.0].
        If values outside this range are passed in, the scaled result
        will overflow int8's range and produce incorrect values.
        This function validates the precondition and raises an error
        if it is not met.

    Parameters
    ----------
    array : np.ndarray
        float32 array with values in [0.0, 1.0].
        Must be the output of normalize().

    Returns
    -------
    dict with keys:
        - "output"           : np.ndarray — int8 array
        - "before"           : dict — memory snapshot before (float32)
        - "after"            : dict — memory snapshot after (int8)
        - "scale_factor"     : int — the multiplier used (127)
        - "max_error"        : float — maximum possible precision loss
        - "bytes_saved"      : int
        - "pct_reduction"    : float
        - "transformation"   : str
    """
    before = _memory_snapshot(array, label="quantize: input (float32)")

    # Validate precondition: values must be in [0.0, 1.0]
    arr_min = float(array.min())
    arr_max = float(array.max())

    if arr_min < -0.001 or arr_max > 1.001:
        raise ValueError(
            f"quantize: input array values must be in [0.0, 1.0]. "
            f"Found range [{arr_min:.6f}, {arr_max:.6f}]. "
            f"Run normalize() before quantize()."
        )

    SCALE_FACTOR = 127  # maps [0.0, 1.0] into [0, 127] within int8 range

    # Scale float32 values into the int8 range.
    # np.round() rounds to nearest integer, minimising precision loss.
    # .astype(np.int8) performs the final dtype conversion.
    output = np.round(array * SCALE_FACTOR).astype(np.int8)

    after  = _memory_snapshot(output, label="quantize: output (int8)")

    bytes_saved   = before["total_bytes"] - after["total_bytes"]
    pct_reduction = (bytes_saved / before["total_bytes"]) * 100

    return {
        "transformation" : "quantize",
        "output"         : output,
        "before"         : before,
        "after"          : after,
        "scale_factor"   : SCALE_FACTOR,
        "max_error"      : round(0.5 / SCALE_FACTOR, 6),
        "bytes_saved"    : bytes_saved,
        "pct_reduction"  : round(pct_reduction, 2),
    }


# ─────────────────────────────────────────────
# SECTION 5: FULL PIPELINE — ALL THREE STEPS
# ─────────────────────────────────────────────

def run_full_pipeline(
    raw_array     : np.ndarray,
    device_key    : str,
    target_shape  : tuple | None = None,
) -> dict:
    """
    Run all three transformations in sequence on one device's data.

    Order:
        1. normalize()  — scale values to [0.0, 1.0]
        2. reshape()    — restructure array to target_shape
        3. quantize()   — convert float32 → int8

    Reshape sits between normalize and quantize because:
        - normalize() requires (n_samples, n_features) to compute per-column stats
        - quantize() works on any shape, so reshaping first is safe
        - The model's expected input shape is established before quantization

    If target_shape is None, reshape is skipped and the array retains
    its original (n_samples, n_features) shape into quantization.

    Parameters
    ----------
    raw_array    : np.ndarray
        float32 array from data_generation.generate_raw_data()["float32_array"]
    device_key   : str
        Name of the source device — used for labelling in reports.
    target_shape : tuple or None
        Desired shape after reshape. Must have same total elements as raw_array.
        If None, reshape step is skipped.

    Returns
    -------
    dict with keys:
        - "device_key"   : str
        - "normalize"    : dict — full normalize() result
        - "reshape"      : dict or None
        - "quantize"     : dict — full quantize() result
        - "final_array"  : np.ndarray — the int8 model-ready array
        - "total_bytes_original" : int
        - "total_bytes_final"    : int
        - "total_pct_reduction"  : float
    """
    # ── Step 1: Normalize ──────────────────────
    norm_result = normalize(raw_array)
    current     = norm_result["output"]

    # ── Step 2: Reshape (optional) ────────────
    reshape_result = None
    if target_shape is not None:
        reshape_result = reshape(current, target_shape)
        current        = reshape_result["output"]

    # ── Step 3: Quantize ──────────────────────
    quant_result = quantize(current)
    final        = quant_result["output"]

    # Overall memory reduction: raw float32 → final int8
    original_bytes = raw_array.nbytes
    final_bytes    = final.nbytes
    total_saved    = original_bytes - final_bytes
    total_pct      = (total_saved / original_bytes) * 100

    return {
        "device_key"            : device_key,
        "normalize"             : norm_result,
        "reshape"               : reshape_result,
        "quantize"              : quant_result,
        "final_array"           : final,
        "total_bytes_original"  : original_bytes,
        "total_bytes_final"     : final_bytes,
        "total_pct_reduction"   : round(total_pct, 2),
    }


# ─────────────────────────────────────────────
# SECTION 6: DISPLAY FUNCTIONS
# ─────────────────────────────────────────────

def _separator(char: str = "─", width: int = 60) -> str:
    return char * width


def print_transformation_report(pipeline_result: dict) -> None:
    """
    Print a full transformation report for one device's pipeline run.

    Shows each transformation step with before/after memory snapshots
    and a final overall memory reduction summary.
    """
    dk = pipeline_result["device_key"]

    print(_separator("═"))
    print(f"  DEVICE  : {dk}")
    print(f"  TRANSFORMATION PIPELINE REPORT")
    print(_separator())

    # ── Normalize ─────────────────────────────
    nr = pipeline_result["normalize"]
    print("\n  ── STEP 1: NORMALIZE ──")
    print(f"  Input  shape : {nr['before']['shape']}  |  "
          f"dtype: {nr['before']['dtype']}  |  "
          f"{nr['before']['total_kb']:.2f} KB")
    print(f"  Output shape : {nr['after']['shape']}  |  "
          f"dtype: {nr['after']['dtype']}  |  "
          f"{nr['after']['total_kb']:.2f} KB")
    print(f"  Value range  : [0.0, 1.0]  (guaranteed by clip)")
    print(f"  Col min used : {nr['col_min']}")
    print(f"  Col max used : {nr['col_max']}")

    # ── Reshape ───────────────────────────────
    rr = pipeline_result["reshape"]
    print("\n  ── STEP 2: RESHAPE ──")
    if rr is None:
        print("  Skipped — no target_shape provided.")
    else:
        print(f"  Input  shape : {rr['original_shape']}")
        print(f"  Output shape : {rr['target_shape']}")
        print(f"  Memory delta : {rr['before']['total_kb']:.2f} KB  →  "
              f"{rr['after']['total_kb']:.2f} KB  (reshape never copies data)")

    # ── Quantize ──────────────────────────────
    qr = pipeline_result["quantize"]
    print("\n  ── STEP 3: QUANTIZE ──")
    print(f"  Input  dtype : {qr['before']['dtype']}  |  "
          f"{qr['before']['total_bytes']:,} bytes  |  "
          f"{qr['before']['total_kb']:.2f} KB")
    print(f"  Output dtype : {qr['after']['dtype']}  |  "
          f"{qr['after']['total_bytes']:,} bytes  |  "
          f"{qr['after']['total_kb']:.2f} KB")
    print(f"  Scale factor : × {qr['scale_factor']}  "
          f"(maps [0.0, 1.0] → [0, {qr['scale_factor']}])")
    print(f"  Max error    : ±{qr['max_error']}  per value")
    print(f"  Bytes saved  : {qr['bytes_saved']:,}  "
          f"({qr['pct_reduction']:.1f}% reduction in this step)")

    # ── Overall ───────────────────────────────
    print("\n  ── OVERALL PIPELINE RESULT ──")
    print(f"  Original  : {pipeline_result['total_bytes_original']:,} bytes  "
          f"(float32, raw)")
    print(f"  Final     : {pipeline_result['total_bytes_final']:,} bytes  "
          f"(int8, model-ready)")
    print(f"  Reduction : {pipeline_result['total_pct_reduction']:.1f}%")
    print(f"  Final shape: {pipeline_result['final_array'].shape}  |  "
          f"dtype: {pipeline_result['final_array'].dtype}")


def print_sample_comparison(
    raw       : np.ndarray,
    normalized: np.ndarray,
    quantized : np.ndarray,
    n_rows    : int = 3,
) -> None:
    """
    Print a side-by-side sample of raw, normalized, and quantized values.

    Shows concretely what each transformation does to the actual numbers —
    not just to the memory footprint.
    """
    print(f"\n  ── SAMPLE VALUE COMPARISON (first {n_rows} rows) ──")
    print(f"  {'Row':<5}  {'Stage':<12}  Values")
    print(f"  {'':<5}  {'─'*12}  {'─'*40}")

    for i in range(min(n_rows, raw.shape[0])):
        raw_vals  = "  ".join(f"{v:8.3f}" for v in raw[i, :4])
        norm_vals = "  ".join(f"{v:8.4f}" for v in normalized[i, :4])

        # quantized may have a different shape after reshape — sample safely
        if quantized.ndim == 2:
            q_row = quantized[i, :4]
        else:
            q_row = quantized.flatten()[i * 4: i * 4 + 4]
        quant_vals = "  ".join(f"{v:8d}" for v in q_row)

        print(f"  {i:<5}  {'raw':<12}  {raw_vals}")
        print(f"  {'':<5}  {'normalized':<12}  {norm_vals}")
        print(f"  {'':<5}  {'quantized':<12}  {quant_vals}")
        if i < n_rows - 1:
            print()


def print_summary_table(all_pipeline_results: list[dict]) -> None:
    """
    Print a one-line-per-device summary of the full pipeline results.
    """
    print("\n")
    print(_separator("═"))
    print("  SUMMARY TABLE — All Devices After Full Pipeline")
    print(_separator())
    header = (
        f"  {'Device':<35} {'Original KB':>12} "
        f"{'Final KB':>10} {'Reduction':>10} {'Final Shape':>16}"
    )
    print(header)
    print(_separator())

    for r in all_pipeline_results:
        orig_kb    = round(r["total_bytes_original"] / 1024, 2)
        final_kb   = round(r["total_bytes_final"] / 1024, 2)
        pct        = r["total_pct_reduction"]
        shape_str  = str(r["final_array"].shape)
        print(
            f"  {r['device_key']:<35} {orig_kb:>12.2f} "
            f"{final_kb:>10.2f} {pct:>9.1f}%  {shape_str:>16}"
        )

    print(_separator("═"))


# ─────────────────────────────────────────────
# SECTION 7: MAIN ENTRY POINT
# ─────────────────────────────────────────────

def main() -> list[dict]:
    """
    Run the full transformation pipeline for all five device types.

    Imports data_generation to produce fresh input arrays, then runs
    normalize → reshape → quantize on each device's float32 array.

    Each device uses a device-appropriate target_shape for the reshape step,
    reflecting what a real model input layer would expect for that device type.

    Returns
    -------
    List of pipeline result dicts, one per device.
    """
    # Import here to avoid circular dependency when main.py imports both modules.
    from data_generation import generate_raw_data

    print("\n")
    print(_separator("═", 60))
    print("  MEMORY-AWARE DATA PIPELINE — Stage 2: Transformations")
    print("  normalize  →  reshape  →  quantize")
    print(_separator("═", 60))
    print(f"  Run timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Each device has a realistic target_shape for its model input.
    # The product of the shape dimensions must equal n_samples × n_features.
    device_target_shapes = {
        "iot_temperature_sensor"    : (100, 5, 5),   # 500×5  → 100 windows of 5×5
        "mobile_phone_accelerometer": (200, 5, 6),   # 1000×6 → 200 windows of 5×6
        "wearable_health_monitor"   : (60, 5, 5),    # 300×5  → 60 windows of 5×5
        "embedded_vision_system"    : (200, 8, 8),   # 200×64 → 200 patches of 8×8
        "autonomous_vehicle_lidar"  : (400, 5, 5),   # 2000×5 → 400 slices of 5×5
    }

    all_results = []

    for device_key, target_shape in device_target_shapes.items():

        # Generate fresh float32 data for this device
        gen = generate_raw_data(device_key)
        raw_float32 = gen["float32_array"]

        # Run all three transformations
        result = run_full_pipeline(
            raw_array    = raw_float32,
            device_key   = device_key,
            target_shape = target_shape,
        )

        # Print full per-device report
        print_transformation_report(result)

        # Print sample values showing what transformations do to actual numbers
        print_sample_comparison(
            raw        = raw_float32,
            normalized = result["normalize"]["output"],
            quantized  = result["final_array"],
        )

        all_results.append(result)
        print()

    print_summary_table(all_results)

    print("\n  Transformation stage complete.")
    print("  int8 arrays are ready for memory_analysis.py and validation.py.\n")

    return all_results


if __name__ == "__main__":
    main()