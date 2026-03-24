"""
main.py
=======
Memory-Aware Data Pipeline for Edge AI
---------------------------------------
Module: Pipeline Orchestrator

Real-World Context:
    Every production pipeline needs a single entry point — one file that
    owns the execution order, connects every module together, handles
    failures cleanly, and produces a final report that tells the engineer
    exactly what happened and whether the pipeline succeeded.

    This is main.py. It does not contain any logic of its own. Its entire
    job is to call the other four modules in the correct order, pass the
    output of each stage into the next, catch any failure at any stage,
    and report the complete pipeline result.

    This separation is deliberate. Each module (data_generation,
    transformations, memory_analysis, validation) can be run, tested,
    and debugged independently. main.py is the glue that connects them
    when the full pipeline needs to run as one unit.

Execution Order:
    Stage 1 — data_generation.py
        Generate fresh float32 sensor arrays for all five device types.

    Stage 2 — transformations.py
        Run normalize → reshape → quantize on each device's array.
        Produce model-ready int8 arrays.

    Stage 3 — memory_analysis.py
        Build the stage ledger, compute total savings per device,
        check final arrays against real hardware RAM budgets.

    Stage 4 — validation.py
        Verify every mathematical guarantee made by every transformation.
        Produce a PASSED / FAILED verdict per device.

    Stage 5 — Final Report
        Summarise all four stages in one consolidated output.
        Exit with code 0 if all devices passed, code 1 if any failed.

How to Run:
    From the project root directory (memory_aware_pipeline/):

        python main.py

Pipeline Position:
    data_generation.py  ──►  transformations.py  ──►  memory_analysis.py
                         ──►  validation.py       ──►  [main.py]
"""

import sys
import os
from datetime import datetime

# ── Path setup ────────────────────────────────────────────────────────────────
# Add src/ to the module search path so main.py can import all four modules
# regardless of the working directory it is run from.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_generation import generate_raw_data
from transformations  import run_full_pipeline
from memory_analysis  import analyse_device, build_stage_ledger
from validation       import validate_pipeline


# ─────────────────────────────────────────────
# SECTION 1: PIPELINE CONFIGURATION
# ─────────────────────────────────────────────

# All five device types and their target reshape dimensions.
# The product of each target_shape must equal n_samples × n_features
# as defined in data_generation.DEVICE_CONFIGS.
#
# These shapes reflect realistic model input structures:
#   - IoT / wearable / LiDAR : windowed time-series (windows, timesteps, features)
#   - Accelerometer           : windowed motion segments
#   - Vision                  : image patches (patches, height, width)

PIPELINE_CONFIG = {
    "iot_temperature_sensor"    : (100, 5, 5),   # 500×5  → 100 windows of 5 timesteps × 5 features
    "mobile_phone_accelerometer": (200, 5, 6),   # 1000×6 → 200 windows of 5 timesteps × 6 axes
    "wearable_health_monitor"   : (60,  5, 5),   # 300×5  → 60  windows of 5 timesteps × 5 features
    "embedded_vision_system"    : (200, 8, 8),   # 200×64 → 200 patches of 8×8 pixels
    "autonomous_vehicle_lidar"  : (400, 5, 5),   # 2000×5 → 400 slices of 5 points × 5 features
}


# ─────────────────────────────────────────────
# SECTION 2: DISPLAY UTILITIES
# ─────────────────────────────────────────────

def _separator(char: str = "─", width: int = 64) -> str:
    return char * width


def _print_header(run_id: str, timestamp: str) -> None:
    print("\n")
    print(_separator("═", 64))
    print("  MEMORY-AWARE DATA PIPELINE FOR EDGE AI")
    print("  Full Pipeline Execution")
    print(_separator("═", 64))
    print(f"  Run ID    : {run_id}")
    print(f"  Timestamp : {timestamp}")
    print(f"  Devices   : {len(PIPELINE_CONFIG)}")
    print(f"  Stages    : Data Generation → Transformations → "
          f"Memory Analysis → Validation")
    print(_separator())


def _print_stage_banner(stage_number: int, stage_name: str) -> None:
    print(f"\n{'═' * 64}")
    print(f"  STAGE {stage_number}  :  {stage_name}")
    print(f"{'═' * 64}\n")


def _print_device_row(
    device_key      : str,
    raw_kb          : float,
    final_kb        : float,
    pct_reduction   : float,
    final_shape     : tuple,
    verdict         : str,
    fits_esp32      : bool,
    fits_coral      : bool,
) -> None:
    """Print one row of the final consolidated report table."""
    verdict_sym = "✓" if verdict == "PASSED" else "✗"
    esp32_sym   = "✓" if fits_esp32 else "✗"
    coral_sym   = "✓" if fits_coral else "✗"
    shape_str   = str(final_shape)

    print(
        f"  {device_key:<35} "
        f"{raw_kb:>8.2f}  "
        f"{final_kb:>7.2f}  "
        f"{pct_reduction:>8.1f}%  "
        f"{shape_str:<14}  "
        f"{verdict_sym} {verdict:<8}  "
        f"{esp32_sym}  {coral_sym}"
    )


def _print_final_report(all_device_results: list[dict]) -> None:
    """
    Print the consolidated final report across all five devices.

    Columns:
        Device | Raw KB | Final KB | Reduction | Shape | Validation | ESP32 | Coral
    """
    print("\n")
    print(_separator("═", 64))
    print("  FINAL PIPELINE REPORT — All Devices")
    print(_separator())

    header = (
        f"  {'Device':<35} "
        f"{'Raw KB':>8}  "
        f"{'Final KB':>7}  "
        f"{'Reduction':>9}  "
        f"{'Final Shape':<14}  "
        f"{'Validation':<12}  "
        f"{'ESP32':>5}  "
        f"{'Coral':>5}"
    )
    print(header)
    print(_separator())

    all_passed = True
    for r in all_device_results:
        if r["validation"]["verdict"] == "FAILED":
            all_passed = False

        _print_device_row(
            device_key    = r["device_key"],
            raw_kb        = r["pipeline"]["total_bytes_original"] / 1024,
            final_kb      = r["pipeline"]["total_bytes_final"]    / 1024,
            pct_reduction = r["pipeline"]["total_pct_reduction"],
            final_shape   = r["pipeline"]["final_array"].shape,
            verdict       = r["validation"]["verdict"],
            fits_esp32    = r["memory"]["ram_fitness"]["ESP32 microcontroller"]["fits"],
            fits_coral    = r["memory"]["ram_fitness"]["Google Coral Edge TPU"]["fits"],
        )

    print(_separator())

    # Overall verdict
    if all_passed:
        print(f"\n  ✓  ALL DEVICES PASSED  —  pipeline is production-ready")
    else:
        failed_devices = [
            r["device_key"] for r in all_device_results
            if r["validation"]["verdict"] == "FAILED"
        ]
        print(f"\n  ✗  PIPELINE FAILED  —  {len(failed_devices)} device(s) did not pass validation:")
        for d in failed_devices:
            print(f"       · {d}")

    print(_separator("═", 64))


def _print_failure_details(all_device_results: list[dict]) -> None:
    """
    If any device failed validation, print the exact failing checks.
    This gives the engineer precise information about what went wrong
    and where — not just a FAILED label.
    """
    failed = [
        r for r in all_device_results
        if r["validation"]["verdict"] == "FAILED"
    ]
    if not failed:
        return

    print("\n")
    print(_separator("═", 64))
    print("  FAILURE DETAILS")
    print(_separator())

    for r in failed:
        print(f"\n  Device  : {r['device_key']}")
        print(f"  Verdict : FAILED")
        for check in r["validation"]["failed_details"]:
            print(f"\n    · Check    : {check['name']}")
            print(f"      Expected : {check['expected']}")
            print(f"      Actual   : {check['actual']}")

    print(_separator("═", 64))


# ─────────────────────────────────────────────
# SECTION 3: STAGE RUNNERS
# ─────────────────────────────────────────────

def run_stage_1_data_generation(seed: int | None = None) -> dict:
    """
    Stage 1: Generate raw float32 arrays for all five devices.

    Parameters
    ----------
    seed : int or None
        Fixed seed for reproducibility. None = fresh data every run.

    Returns
    -------
    dict mapping device_key → generate_raw_data() result dict
    """
    print("  Generating sensor data for all devices ...\n")

    generated = {}
    for device_key in PIPELINE_CONFIG:
        gen = generate_raw_data(device_key, seed=seed)
        generated[device_key] = gen

        shape    = gen["float32_array"].shape
        kb       = gen["float32_array"].nbytes / 1024
        print(f"  ✓  {device_key:<35}  shape={shape}  {kb:.2f} KB  "
              f"seed={gen['seed_used']}")

    print(f"\n  Stage 1 complete — {len(generated)} device arrays generated.\n")
    return generated


def run_stage_2_transformations(generated: dict) -> dict:
    """
    Stage 2: Run normalize → reshape → quantize on each device's array.

    Parameters
    ----------
    generated : dict — output of run_stage_1_data_generation()

    Returns
    -------
    dict mapping device_key → run_full_pipeline() result dict
    """
    print("  Running normalize → reshape → quantize ...\n")

    pipelines = {}
    for device_key, target_shape in PIPELINE_CONFIG.items():
        raw_float32 = generated[device_key]["float32_array"]
        result      = run_full_pipeline(
            raw_array    = raw_float32,
            device_key   = device_key,
            target_shape = target_shape,
        )
        pipelines[device_key] = result

        orig_kb  = result["total_bytes_original"] / 1024
        final_kb = result["total_bytes_final"]    / 1024
        pct      = result["total_pct_reduction"]
        shape    = result["final_array"].shape
        print(f"  ✓  {device_key:<35}  "
              f"{orig_kb:.2f} KB  →  {final_kb:.2f} KB  "
              f"({pct:.0f}% reduction)  shape={shape}")

    print(f"\n  Stage 2 complete — {len(pipelines)} devices transformed.\n")
    return pipelines


def run_stage_3_memory_analysis(pipelines: dict) -> dict:
    """
    Stage 3: Build stage ledgers and RAM fitness checks for all devices.

    Parameters
    ----------
    pipelines : dict — output of run_stage_2_transformations()

    Returns
    -------
    dict mapping device_key → analyse_device() result dict
    """
    print("  Analysing memory at each pipeline stage ...\n")

    analyses = {}
    for device_key, pipeline_result in pipelines.items():
        analysis = analyse_device(pipeline_result)
        analyses[device_key] = analysis

        saved_kb   = analysis["total_bytes_saved"] / 1024
        pct        = analysis["total_pct_saved"]
        esp32_fits = analysis["ram_fitness"]["ESP32 microcontroller"]["fits"]
        coral_fits = analysis["ram_fitness"]["Google Coral Edge TPU"]["fits"]
        esp32_sym  = "✓" if esp32_fits else "✗"
        coral_sym  = "✓" if coral_fits else "✗"

        print(f"  ✓  {device_key:<35}  "
              f"saved {saved_kb:.2f} KB ({pct:.0f}%)  "
              f"ESP32:{esp32_sym}  Coral:{coral_sym}")

    print(f"\n  Stage 3 complete — memory analysis done for {len(analyses)} devices.\n")
    return analyses


def run_stage_4_validation(generated: dict, pipelines: dict) -> dict:
    """
    Stage 4: Validate every transformation guarantee for all devices.

    Parameters
    ----------
    generated : dict — output of run_stage_1_data_generation()
    pipelines : dict — output of run_stage_2_transformations()

    Returns
    -------
    dict mapping device_key → validate_pipeline() result dict
    """
    print("  Validating all transformation guarantees ...\n")

    validations = {}
    all_passed  = True

    for device_key, pipeline_result in pipelines.items():
        raw_float32       = generated[device_key]["float32_array"]
        validation_result = validate_pipeline(
            raw_array       = raw_float32,
            pipeline_result = pipeline_result,
        )
        validations[device_key] = validation_result

        verdict  = validation_result["verdict"]
        total    = validation_result["total_checks"]
        passed   = validation_result["passed_checks"]
        symbol   = "✓" if verdict == "PASSED" else "✗"

        if verdict == "FAILED":
            all_passed = False

        print(f"  {symbol}  {device_key:<35}  "
              f"{passed}/{total} checks passed  [{verdict}]")

    overall = "ALL PASSED" if all_passed else "FAILURES DETECTED"
    print(f"\n  Stage 4 complete — validation {overall}.\n")
    return validations


# ─────────────────────────────────────────────
# SECTION 4: MAIN ORCHESTRATOR
# ─────────────────────────────────────────────

def main(seed: int | None = None) -> int:
    """
    Orchestrate the full Memory-Aware Data Pipeline for Edge AI.

    Runs all four stages in sequence. If any stage raises an unhandled
    exception, the pipeline halts immediately and reports the failure
    with the stage name and error message. This prevents a broken stage
    from silently producing corrupted output that propagates downstream.

    Parameters
    ----------
    seed : int or None
        If None, fresh data is generated on every run (default behaviour).
        Pass an integer to fix the seed for reproducibility across runs.

    Returns
    -------
    int
        0 — all devices passed all validation checks (success)
        1 — one or more devices failed validation, or a stage raised an error
    """
    # Generate a unique run identifier from the timestamp.
    # This allows multiple pipeline runs to be distinguished in logs.
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_id    = datetime.now().strftime("RUN-%Y%m%d-%H%M%S")

    _print_header(run_id, timestamp)

    all_device_results = []
    exit_code          = 0

    try:

        # ── Stage 1 ───────────────────────────
        _print_stage_banner(1, "Data Generation")
        generated = run_stage_1_data_generation(seed=seed)

        # ── Stage 2 ───────────────────────────
        _print_stage_banner(2, "Transformations  (normalize → reshape → quantize)")
        pipelines = run_stage_2_transformations(generated)

        # ── Stage 3 ───────────────────────────
        _print_stage_banner(3, "Memory Analysis")
        analyses = run_stage_3_memory_analysis(pipelines)

        # ── Stage 4 ───────────────────────────
        _print_stage_banner(4, "Validation")
        validations = run_stage_4_validation(generated, pipelines)

        # ── Assemble consolidated result ───────
        # One dict per device combining all four stage outputs.
        for device_key in PIPELINE_CONFIG:
            all_device_results.append({
                "device_key" : device_key,
                "generated"  : generated[device_key],
                "pipeline"   : pipelines[device_key],
                "memory"     : analyses[device_key],
                "validation" : validations[device_key],
            })

        # ── Final report ───────────────────────
        _print_final_report(all_device_results)
        _print_failure_details(all_device_results)

        # Set exit code based on validation outcome
        any_failed = any(
            r["validation"]["verdict"] == "FAILED"
            for r in all_device_results
        )
        exit_code = 1 if any_failed else 0

    except Exception as error:
        # A stage raised an unhandled exception.
        # Report it clearly rather than printing a raw traceback.
        print("\n")
        print(_separator("═", 64))
        print("  PIPELINE ERROR — execution halted")
        print(_separator())
        print(f"  Error type : {type(error).__name__}")
        print(f"  Message    : {str(error)}")
        print(_separator("═", 64))
        print("\n  The pipeline did not complete. Check the error above.")
        print("  Run the individual stage files to isolate the problem:\n")
        print("      python src/data_generation.py")
        print("      python src/transformations.py")
        print("      python src/memory_analysis.py")
        print("      python src/validation.py")
        print()
        exit_code = 1

    finally:
        # Always print the completion timestamp, even on failure.
        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n  Pipeline finished at : {end_time}")
        print(f"  Exit code            : {exit_code}")
        print(f"  {'Success' if exit_code == 0 else 'Failed'}\n")

    return exit_code


# ─────────────────────────────────────────────
# SECTION 5: ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # sys.exit() passes the return value of main() to the operating system
    # as the process exit code. This allows CI/CD systems, shell scripts,
    # and test runners to detect whether the pipeline succeeded or failed
    # without parsing the printed output.
    #
    # Exit code 0 = success (Unix convention)
    # Exit code 1 = failure
    sys.exit(main())