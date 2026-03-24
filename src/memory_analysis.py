"""
memory_analysis.py
==================
Memory-Aware Data Pipeline for Edge AI
---------------------------------------
Module: Memory Analysis

Real-World Context:
    On edge devices — IoT sensors, mobile phones, embedded systems —
    RAM is the hardest constraint. A pipeline that works on a laptop
    will silently fail on a device with 256 KB of RAM if no one tracked
    how much memory each stage consumed.

    Memory analysis is the discipline of measuring, recording, and
    reporting the exact memory footprint at every stage of a pipeline.
    It answers three questions that every edge AI engineer must answer
    before deployment:

    1. How much memory does each transformation stage consume?
    2. How much memory was saved at each step, and by what mechanism?
    3. Does the final array fit within the target device's RAM budget?

    This module takes the output of transformations.py — which already
    contains before/after memory snapshots at each step — and performs
    a structured analysis across all stages and all devices. It produces
    a stage-by-stage memory ledger, identifies the most and least
    memory-efficient transformations, and checks the final array against
    real device RAM budgets.

Pipeline Position:
    data_generation.py  ──►  transformations.py  ──►  [memory_analysis.py]
                                                   ──►  validation.py
                                                   ──►  main.py

Input:
    The list of pipeline result dicts produced by
    transformations.run_full_pipeline() — one dict per device.

Output:
    A structured memory report per device and a cross-device comparison,
    including a device RAM budget fitness check against real-world targets.
"""

import numpy as np
from datetime import datetime


# ─────────────────────────────────────────────
# SECTION 1: REAL DEVICE RAM BUDGETS
# ─────────────────────────────────────────────

# These are real RAM capacities for real edge device categories.
# The pipeline checks whether the final int8 array fits within each budget.
# Units: bytes.

DEVICE_RAM_BUDGETS = {
    "Arduino Uno (ATmega328P)"    :      2_048,   #    2 KB  — microcontroller
    "ESP32 microcontroller"       :    520_000,   #  520 KB  — IoT module
    "Raspberry Pi Pico"           :    264_000,   #  264 KB  — embedded
    "STM32F4 (Cortex-M4)"         :    192_000,   #  192 KB  — embedded AI
    "Google Coral Edge TPU"       :  8_000_000,   #    8 MB  — edge AI accelerator
    "Raspberry Pi Zero 2W"        :512_000_000,   #  512 MB  — single-board computer
    "Mobile phone (low-end)"      :512_000_000,   #  512 MB  — typical low-end phone
}


# ─────────────────────────────────────────────
# SECTION 2: STAGE LEDGER BUILDER
# ─────────────────────────────────────────────

def build_stage_ledger(pipeline_result: dict) -> list[dict]:
    """
    Extract every before/after memory snapshot from a pipeline result
    and assemble them into a sequential stage-by-stage ledger.

    Each entry in the ledger represents one transition — the state of
    the array before a transformation and after it — with the memory
    delta calculated explicitly.

    Parameters
    ----------
    pipeline_result : dict
        Output of transformations.run_full_pipeline() for one device.

    Returns
    -------
    list of dicts, each containing:
        - stage_name    : str
        - before_bytes  : int
        - after_bytes   : int
        - before_kb     : float
        - after_kb      : float
        - delta_bytes   : int   (negative = memory saved)
        - delta_kb      : float
        - pct_change    : float (negative = reduction)
        - before_dtype  : str
        - after_dtype   : str
        - before_shape  : tuple
        - after_shape   : tuple
        - mechanism     : str   (explains why memory changed or did not)
    """
    ledger = []

    # ── Stage 1: Raw float64 → float32 ────────
    # This transition happened in data_generation.py when the raw float64
    # array was cast to float32. We reconstruct the before state from
    # the normalize step's input (which is already float32) by doubling
    # its byte count — float64 has exactly 2× the bytes of float32.
    norm_before = pipeline_result["normalize"]["before"]
    float32_bytes = norm_before["total_bytes"]
    float64_bytes = float32_bytes * 2   # float64 = 8 bytes, float32 = 4 bytes

    ledger.append(_ledger_entry(
        stage_name   = "dtype cast: float64 → float32",
        before_bytes = float64_bytes,
        after_bytes  = float32_bytes,
        before_dtype = "float64",
        after_dtype  = "float32",
        before_shape = norm_before["shape"],
        after_shape  = norm_before["shape"],
        mechanism    = (
            "Each element reduced from 8 bytes to 4 bytes. "
            "Values preserved with minor precision loss (float64: 15 sig figs, "
            "float32: 7 sig figs). Shape unchanged."
        ),
    ))

    # ── Stage 2: Normalize ────────────────────
    nr = pipeline_result["normalize"]
    ledger.append(_ledger_entry(
        stage_name   = "normalize: float32 → float32",
        before_bytes = nr["before"]["total_bytes"],
        after_bytes  = nr["after"]["total_bytes"],
        before_dtype = nr["before"]["dtype"],
        after_dtype  = nr["after"]["dtype"],
        before_shape = nr["before"]["shape"],
        after_shape  = nr["after"]["shape"],
        mechanism    = (
            "Values rescaled to [0.0, 1.0] per column. "
            "dtype and shape unchanged. Memory delta is zero — "
            "normalization transforms values, not structure or dtype."
        ),
    ))

    # ── Stage 3: Reshape (if applied) ─────────
    rr = pipeline_result["reshape"]
    if rr is not None:
        ledger.append(_ledger_entry(
            stage_name   = "reshape: restructure dimensions",
            before_bytes = rr["before"]["total_bytes"],
            after_bytes  = rr["after"]["total_bytes"],
            before_dtype = rr["before"]["dtype"],
            after_dtype  = rr["after"]["dtype"],
            before_shape = rr["original_shape"],
            after_shape  = rr["target_shape"],
            mechanism    = (
                "Array dimensions reorganised. No data copied — "
                "reshape returns a view of the same memory. "
                "Total bytes identical before and after."
            ),
        ))

    # ── Stage 4: Quantize ─────────────────────
    qr = pipeline_result["quantize"]
    ledger.append(_ledger_entry(
        stage_name   = "quantize: float32 → int8",
        before_bytes = qr["before"]["total_bytes"],
        after_bytes  = qr["after"]["total_bytes"],
        before_dtype = qr["before"]["dtype"],
        after_dtype  = qr["after"]["dtype"],
        before_shape = qr["before"]["shape"],
        after_shape  = qr["after"]["shape"],
        mechanism    = (
            f"Each element reduced from 4 bytes (float32) to 1 byte (int8). "
            f"Scale factor: ×{qr['scale_factor']}. "
            f"Max precision error per value: ±{qr['max_error']}. "
            f"75% memory reduction."
        ),
    ))

    return ledger


def _ledger_entry(
    stage_name   : str,
    before_bytes : int,
    after_bytes  : int,
    before_dtype : str,
    after_dtype  : str,
    before_shape : tuple,
    after_shape  : tuple,
    mechanism    : str,
) -> dict:
    """Build one ledger entry with delta calculations."""
    delta_bytes = after_bytes - before_bytes   # negative = memory saved
    pct_change  = (delta_bytes / before_bytes * 100) if before_bytes > 0 else 0.0

    return {
        "stage_name"   : stage_name,
        "before_bytes" : before_bytes,
        "after_bytes"  : after_bytes,
        "before_kb"    : round(before_bytes / 1024, 4),
        "after_kb"     : round(after_bytes  / 1024, 4),
        "delta_bytes"  : delta_bytes,
        "delta_kb"     : round(delta_bytes  / 1024, 4),
        "pct_change"   : round(pct_change, 2),
        "before_dtype" : before_dtype,
        "after_dtype"  : after_dtype,
        "before_shape" : before_shape,
        "after_shape"  : after_shape,
        "mechanism"    : mechanism,
    }


# ─────────────────────────────────────────────
# SECTION 3: RAM BUDGET FITNESS CHECK
# ─────────────────────────────────────────────

def check_ram_fitness(final_bytes: int, device_key: str) -> dict:
    """
    Check whether the final array fits within each real device's RAM budget.

    In production, this check determines whether a pipeline configuration
    is viable for a given deployment target. If the array does not fit,
    the engineer must either apply more aggressive compression or choose
    a device with more RAM.

    Parameters
    ----------
    final_bytes : int
        The byte count of the final int8 array after all transformations.
    device_key : str
        The source device name — used for labelling only.

    Returns
    -------
    dict mapping each device name to a fitness result dict containing:
        - fits          : bool
        - budget_bytes  : int
        - final_bytes   : int
        - headroom_bytes: int  (budget - final; negative = does not fit)
        - headroom_pct  : float
        - verdict       : str
    """
    results = {}

    for hw_device, budget_bytes in DEVICE_RAM_BUDGETS.items():
        headroom_bytes = budget_bytes - final_bytes
        headroom_pct   = (headroom_bytes / budget_bytes) * 100
        fits           = headroom_bytes >= 0

        if fits:
            verdict = (
                f"FITS  —  {headroom_pct:.1f}% of RAM remains after loading array"
            )
        else:
            over_by = abs(headroom_bytes)
            verdict = (
                f"DOES NOT FIT  —  array exceeds budget by {over_by:,} bytes "
                f"({over_by/1024:.2f} KB)"
            )

        results[hw_device] = {
            "fits"           : fits,
            "budget_bytes"   : budget_bytes,
            "final_bytes"    : final_bytes,
            "headroom_bytes" : headroom_bytes,
            "headroom_pct"   : round(headroom_pct, 2),
            "verdict"        : verdict,
        }

    return results


# ─────────────────────────────────────────────
# SECTION 4: FULL DEVICE ANALYSIS
# ─────────────────────────────────────────────

def analyse_device(pipeline_result: dict) -> dict:
    """
    Run the complete memory analysis for one device's pipeline result.

    Builds the stage ledger, computes cumulative savings,
    identifies which stage saved the most memory, and runs
    the RAM budget fitness check.

    Parameters
    ----------
    pipeline_result : dict
        Output of transformations.run_full_pipeline() for one device.

    Returns
    -------
    dict with keys:
        - device_key          : str
        - ledger              : list[dict]
        - total_bytes_start   : int   (float64 estimate)
        - total_bytes_end     : int   (int8 final)
        - total_bytes_saved   : int
        - total_pct_saved     : float
        - biggest_saving_stage: str
        - ram_fitness         : dict
    """
    ledger = build_stage_ledger(pipeline_result)

    total_bytes_start = ledger[0]["before_bytes"]
    total_bytes_end   = pipeline_result["total_bytes_final"]
    total_bytes_saved = total_bytes_start - total_bytes_end
    total_pct_saved   = (total_bytes_saved / total_bytes_start) * 100

    # Identify the stage with the largest absolute memory reduction
    saving_stages = [e for e in ledger if e["delta_bytes"] < 0]
    if saving_stages:
        biggest = min(saving_stages, key=lambda e: e["delta_bytes"])
        biggest_saving_stage = (
            f"{biggest['stage_name']}  "
            f"({abs(biggest['delta_kb']):.2f} KB saved, "
            f"{abs(biggest['pct_change']):.1f}% reduction)"
        )
    else:
        biggest_saving_stage = "No memory-saving stage detected"

    ram_fitness = check_ram_fitness(
        final_bytes = total_bytes_end,
        device_key  = pipeline_result["device_key"],
    )

    return {
        "device_key"           : pipeline_result["device_key"],
        "ledger"               : ledger,
        "total_bytes_start"    : total_bytes_start,
        "total_bytes_end"      : total_bytes_end,
        "total_bytes_saved"    : total_bytes_saved,
        "total_pct_saved"      : round(total_pct_saved, 2),
        "biggest_saving_stage" : biggest_saving_stage,
        "ram_fitness"          : ram_fitness,
    }


# ─────────────────────────────────────────────
# SECTION 5: DISPLAY FUNCTIONS
# ─────────────────────────────────────────────

def _separator(char: str = "─", width: int = 60) -> str:
    return char * width


def print_stage_ledger(analysis: dict) -> None:
    """Print the full stage-by-stage memory ledger for one device."""
    print(_separator("═"))
    print(f"  DEVICE  : {analysis['device_key']}")
    print(f"  MEMORY STAGE LEDGER")
    print(_separator())

    for i, entry in enumerate(analysis["ledger"]):
        direction = "▼" if entry["delta_bytes"] < 0 else ("─" if entry["delta_bytes"] == 0 else "▲")
        print(f"\n  Stage {i + 1}: {entry['stage_name']}")
        print(f"  {'Before':<16}: {entry['before_bytes']:>10,} bytes  "
              f"({entry['before_kb']:.2f} KB)  dtype={entry['before_dtype']}  "
              f"shape={entry['before_shape']}")
        print(f"  {'After':<16}: {entry['after_bytes']:>10,} bytes  "
              f"({entry['after_kb']:.2f} KB)  dtype={entry['after_dtype']}  "
              f"shape={entry['after_shape']}")
        print(f"  {'Delta':<16}: {direction} {entry['delta_bytes']:>+,} bytes  "
              f"({entry['delta_kb']:+.2f} KB)  [{entry['pct_change']:+.1f}%]")
        print(f"  {'Mechanism':<16}: {entry['mechanism']}")

    print(_separator())
    print(f"\n  TOTAL REDUCTION:")
    print(f"  Start : {analysis['total_bytes_start']:,} bytes  "
          f"({analysis['total_bytes_start']/1024:.2f} KB)")
    print(f"  End   : {analysis['total_bytes_end']:,} bytes  "
          f"({analysis['total_bytes_end']/1024:.2f} KB)")
    print(f"  Saved : {analysis['total_bytes_saved']:,} bytes  "
          f"({analysis['total_bytes_saved']/1024:.2f} KB)  "
          f"[{analysis['total_pct_saved']:.1f}%]")
    print(f"\n  Biggest saving stage:")
    print(f"  {analysis['biggest_saving_stage']}")


def print_ram_fitness(analysis: dict) -> None:
    """Print the RAM budget fitness check for one device."""
    print(f"\n  ── RAM BUDGET FITNESS CHECK ──")
    print(f"  Final array size: {analysis['total_bytes_end']:,} bytes  "
          f"({analysis['total_bytes_end']/1024:.2f} KB)")
    print()

    for hw_device, result in analysis["ram_fitness"].items():
        status = "✓" if result["fits"] else "✗"
        budget_kb = result["budget_bytes"] / 1024
        print(f"  {status}  {hw_device:<35}  "
              f"Budget: {budget_kb:>8.0f} KB  |  {result['verdict']}")


def print_cross_device_summary(all_analyses: list[dict]) -> None:
    """
    Print a cross-device memory comparison table.

    Shows every device's start size, end size, total saving,
    and which hardware targets the final array fits on.
    """
    print("\n")
    print(_separator("═"))
    print("  CROSS-DEVICE MEMORY ANALYSIS SUMMARY")
    print(_separator())

    header = (
        f"  {'Device':<35} {'Start KB':>10} {'End KB':>8} "
        f"{'Saved KB':>10} {'Saved %':>9}"
    )
    print(header)
    print(_separator())

    for a in all_analyses:
        start_kb = a["total_bytes_start"] / 1024
        end_kb   = a["total_bytes_end"]   / 1024
        saved_kb = a["total_bytes_saved"] / 1024
        pct      = a["total_pct_saved"]
        print(
            f"  {a['device_key']:<35} {start_kb:>10.2f} {end_kb:>8.2f} "
            f"{saved_kb:>10.2f} {pct:>8.1f}%"
        )

    print(_separator())

    # Which hardware targets every device fits on
    print("\n  RAM FITNESS MATRIX  (✓ = fits,  ✗ = does not fit)\n")

    hw_names = list(DEVICE_RAM_BUDGETS.keys())

    # Header row
    print(f"  {'Device':<35}", end="")
    for hw in hw_names:
        short = hw.split("(")[0].strip()[:16]
        print(f"  {short:<16}", end="")
    print()
    print(_separator("─", 60 + len(hw_names) * 18))

    for a in all_analyses:
        print(f"  {a['device_key']:<35}", end="")
        for hw in hw_names:
            fits   = a["ram_fitness"][hw]["fits"]
            symbol = "  ✓" if fits else "  ✗"
            print(f"  {symbol:<16}", end="")
        print()

    print(_separator("═"))


# ─────────────────────────────────────────────
# SECTION 6: MAIN ENTRY POINT
# ─────────────────────────────────────────────

def main() -> list[dict]:
    """
    Run memory analysis across all five device pipeline results.

    Imports data_generation and transformations to produce fresh pipeline
    results, then runs the full memory analysis on each.

    Returns
    -------
    List of analysis dicts, one per device.
    """
    from data_generation import generate_raw_data
    from transformations import run_full_pipeline

    print("\n")
    print(_separator("═", 60))
    print("  MEMORY-AWARE DATA PIPELINE — Stage 3: Memory Analysis")
    print("  Stage ledger  ·  savings breakdown  ·  RAM fitness check")
    print(_separator("═", 60))
    print(f"  Run timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    device_target_shapes = {
        "iot_temperature_sensor"    : (100, 5, 5),
        "mobile_phone_accelerometer": (200, 5, 6),
        "wearable_health_monitor"   : (60, 5, 5),
        "embedded_vision_system"    : (200, 8, 8),
        "autonomous_vehicle_lidar"  : (400, 5, 5),
    }

    all_analyses = []

    for device_key, target_shape in device_target_shapes.items():

        # Generate fresh data and run transformations
        gen    = generate_raw_data(device_key)
        result = run_full_pipeline(
            raw_array    = gen["float32_array"],
            device_key   = device_key,
            target_shape = target_shape,
        )

        # Run memory analysis on the pipeline result
        analysis = analyse_device(result)

        # Print per-device reports
        print_stage_ledger(analysis)
        print_ram_fitness(analysis)
        all_analyses.append(analysis)
        print()

    # Print cross-device summary and RAM fitness matrix
    print_cross_device_summary(all_analyses)

    print("\n  Memory analysis complete.")
    print("  Results ready for validation.py.\n")

    return all_analyses


if __name__ == "__main__":
    main()