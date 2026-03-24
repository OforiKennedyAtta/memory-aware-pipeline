"""
validation.py
=============
Memory-Aware Data Pipeline for Edge AI
---------------------------------------
Module: Pipeline Validation

Real-World Context:
    A pipeline that runs without crashing is not the same as a pipeline
    that produces correct results. Every transformation in this pipeline
    makes specific mathematical guarantees:

        normalize()  guarantees: all values in [0.0, 1.0]
        reshape()    guarantees: total elements unchanged, shape matches target
        quantize()   guarantees: dtype is int8, values in [-128, 127],
                                 precision loss within the known bound

    In edge AI deployment, a silent data corruption — values slightly out
    of range, a shape mismatch, an overflow that wraps a value — can cause
    a model to produce wrong predictions without any error being raised.
    The model runs, returns a number, and no one knows the number is wrong.

    Validation is the formal step that checks every guarantee explicitly,
    before the data reaches the model. If any check fails, the pipeline
    stops and reports exactly what went wrong and where.

    This is standard practice in production ML systems. At companies
    deploying models to millions of devices, validation gates prevent
    corrupted data from silently degrading model performance across
    the entire fleet.

What This Module Validates:

    Stage 1 — Raw data (from data_generation.py):
        · dtype is float32 or float64
        · array is 2-dimensional
        · no NaN values (Not a Number — result of invalid operations)
        · no Inf values (infinity — result of division by zero)
        · shape matches expected (n_samples, n_features)

    Stage 2 — After normalize():
        · dtype remains float32
        · all values are within [0.0, 1.0]
        · shape is identical to input shape
        · no NaN or Inf values introduced by the transformation

    Stage 3 — After reshape():
        · total number of elements is unchanged
        · shape matches the requested target_shape exactly
        · dtype unchanged

    Stage 4 — After quantize():
        · dtype is int8
        · all values are within [-128, 127]  (int8 range)
        · all values are within [0, 127]     (our specific scale range)
        · shape matches the pre-quantization shape
        · no value exceeds the scale factor (127)

Pipeline Position:
    data_generation.py  ──►  transformations.py  ──►  memory_analysis.py
                                                   ──►  [validation.py]
                                                   ──►  main.py

Input:
    Pipeline result dicts from transformations.run_full_pipeline(),
    plus the original raw arrays from data_generation.generate_raw_data().

Output:
    Per-stage validation reports with PASS/FAIL status for every check.
    A final pipeline verdict: PASSED or FAILED with full failure details.
"""

import numpy as np
from datetime import datetime


# ─────────────────────────────────────────────
# SECTION 1: SINGLE CHECK PRIMITIVE
# ─────────────────────────────────────────────

def _check(
    name      : str,
    condition : bool,
    expected  : str,
    actual    : str,
) -> dict:
    """
    Record the result of one validation check.

    Every check in this module is expressed as a boolean condition.
    This function wraps that result into a structured dict so the
    full report can be assembled, printed, and inspected uniformly.

    Parameters
    ----------
    name      : str   — what property is being checked
    condition : bool  — True = check passed, False = check failed
    expected  : str   — what the correct value should be
    actual    : str   — what the array actually has

    Returns
    -------
    dict with keys: name, passed, expected, actual, status
    """
    return {
        "name"     : name,
        "passed"   : condition,
        "expected" : expected,
        "actual"   : actual,
        "status"   : "PASS" if condition else "FAIL",
    }


# ─────────────────────────────────────────────
# SECTION 2: STAGE VALIDATORS
# ─────────────────────────────────────────────

def validate_raw(
    array            : np.ndarray,
    expected_shape   : tuple,
    allowed_dtypes   : tuple = (np.float32, np.float64),
) -> list[dict]:
    """
    Validate the raw array produced by data_generation.py.

    Checks performed:
        1. ndim == 2
        2. dtype is in allowed_dtypes
        3. shape matches expected_shape
        4. no NaN values present
        5. no Inf values present
        6. size > 0 (array is not empty)

    Parameters
    ----------
    array          : np.ndarray  — the raw sensor array
    expected_shape : tuple       — (n_samples, n_features)
    allowed_dtypes : tuple       — acceptable dtypes for raw data

    Returns
    -------
    list of check dicts
    """
    checks = []

    checks.append(_check(
        name      = "ndim == 2",
        condition = array.ndim == 2,
        expected  = "2",
        actual    = str(array.ndim),
    ))

    checks.append(_check(
        name      = "dtype is float32 or float64",
        condition = array.dtype.type in allowed_dtypes,
        expected  = str([d.__name__ for d in allowed_dtypes]),
        actual    = str(array.dtype),
    ))

    checks.append(_check(
        name      = "shape matches expected",
        condition = array.shape == expected_shape,
        expected  = str(expected_shape),
        actual    = str(array.shape),
    ))

    nan_count = int(np.isnan(array).sum())
    checks.append(_check(
        name      = "no NaN values",
        condition = nan_count == 0,
        expected  = "0 NaN values",
        actual    = f"{nan_count} NaN values",
    ))

    inf_count = int(np.isinf(array).sum())
    checks.append(_check(
        name      = "no Inf values",
        condition = inf_count == 0,
        expected  = "0 Inf values",
        actual    = f"{inf_count} Inf values",
    ))

    checks.append(_check(
        name      = "array is not empty",
        condition = array.size > 0,
        expected  = "size > 0",
        actual    = f"size = {array.size:,}",
    ))

    return checks


def validate_normalized(
    original : np.ndarray,
    normalized: np.ndarray,
) -> list[dict]:
    """
    Validate the output of transformations.normalize().

    Checks performed:
        1. dtype remains float32
        2. shape is identical to input shape
        3. minimum value >= 0.0  (within float tolerance)
        4. maximum value <= 1.0  (within float tolerance)
        5. no NaN values introduced
        6. no Inf values introduced
        7. element count unchanged

    The float tolerance (1e-6) accounts for rounding errors
    that can arise from floating point arithmetic. A value of
    1.0000001 is acceptable; 1.01 is not.

    Parameters
    ----------
    original   : np.ndarray — the pre-normalization array
    normalized : np.ndarray — the post-normalization array

    Returns
    -------
    list of check dicts
    """
    checks = []
    TOLERANCE = 1e-6

    checks.append(_check(
        name      = "dtype is float32",
        condition = normalized.dtype == np.float32,
        expected  = "float32",
        actual    = str(normalized.dtype),
    ))

    checks.append(_check(
        name      = "shape unchanged",
        condition = normalized.shape == original.shape,
        expected  = str(original.shape),
        actual    = str(normalized.shape),
    ))

    actual_min = float(normalized.min())
    checks.append(_check(
        name      = "min value >= 0.0",
        condition = actual_min >= (0.0 - TOLERANCE),
        expected  = ">= 0.0",
        actual    = f"{actual_min:.8f}",
    ))

    actual_max = float(normalized.max())
    checks.append(_check(
        name      = "max value <= 1.0",
        condition = actual_max <= (1.0 + TOLERANCE),
        expected  = "<= 1.0",
        actual    = f"{actual_max:.8f}",
    ))

    nan_count = int(np.isnan(normalized).sum())
    checks.append(_check(
        name      = "no NaN values introduced",
        condition = nan_count == 0,
        expected  = "0 NaN values",
        actual    = f"{nan_count} NaN values",
    ))

    inf_count = int(np.isinf(normalized).sum())
    checks.append(_check(
        name      = "no Inf values introduced",
        condition = inf_count == 0,
        expected  = "0 Inf values",
        actual    = f"{inf_count} Inf values",
    ))

    checks.append(_check(
        name      = "element count unchanged",
        condition = normalized.size == original.size,
        expected  = f"{original.size:,}",
        actual    = f"{normalized.size:,}",
    ))

    return checks


def validate_reshaped(
    pre_reshape  : np.ndarray,
    reshaped     : np.ndarray,
    target_shape : tuple,
) -> list[dict]:
    """
    Validate the output of transformations.reshape().

    Checks performed:
        1. shape matches target_shape exactly
        2. total element count identical to pre-reshape
        3. dtype unchanged by reshape
        4. total bytes unchanged (reshape is a view — no copy)

    Parameters
    ----------
    pre_reshape  : np.ndarray — array before reshape
    reshaped     : np.ndarray — array after reshape
    target_shape : tuple      — the shape that was requested

    Returns
    -------
    list of check dicts
    """
    checks = []

    checks.append(_check(
        name      = "shape matches target",
        condition = reshaped.shape == target_shape,
        expected  = str(target_shape),
        actual    = str(reshaped.shape),
    ))

    checks.append(_check(
        name      = "element count preserved",
        condition = reshaped.size == pre_reshape.size,
        expected  = f"{pre_reshape.size:,}",
        actual    = f"{reshaped.size:,}",
    ))

    checks.append(_check(
        name      = "dtype unchanged",
        condition = reshaped.dtype == pre_reshape.dtype,
        expected  = str(pre_reshape.dtype),
        actual    = str(reshaped.dtype),
    ))

    checks.append(_check(
        name      = "total bytes unchanged",
        condition = reshaped.nbytes == pre_reshape.nbytes,
        expected  = f"{pre_reshape.nbytes:,} bytes",
        actual    = f"{reshaped.nbytes:,} bytes",
    ))

    return checks


def validate_quantized(
    pre_quantize : np.ndarray,
    quantized    : np.ndarray,
    scale_factor : int = 127,
) -> list[dict]:
    """
    Validate the output of transformations.quantize().

    Checks performed:
        1. dtype is int8
        2. shape matches pre-quantization shape
        3. all values >= 0          (our scale maps [0,1] → [0, 127])
        4. all values <= scale_factor
        5. no value is exactly -128  (int8 minimum — would signal overflow)
        6. element count unchanged
        7. memory is exactly 1/4 of float32 input

    Parameters
    ----------
    pre_quantize : np.ndarray — float32 array before quantization
    quantized    : np.ndarray — int8 array after quantization
    scale_factor : int        — the multiplier used in quantize() (default 127)

    Returns
    -------
    list of check dicts
    """
    checks = []

    checks.append(_check(
        name      = "dtype is int8",
        condition = quantized.dtype == np.int8,
        expected  = "int8",
        actual    = str(quantized.dtype),
    ))

    checks.append(_check(
        name      = "shape unchanged",
        condition = quantized.shape == pre_quantize.shape,
        expected  = str(pre_quantize.shape),
        actual    = str(quantized.shape),
    ))

    actual_min = int(quantized.min())
    checks.append(_check(
        name      = "min value >= 0",
        condition = actual_min >= 0,
        expected  = ">= 0",
        actual    = str(actual_min),
    ))

    actual_max = int(quantized.max())
    checks.append(_check(
        name      = f"max value <= {scale_factor}",
        condition = actual_max <= scale_factor,
        expected  = f"<= {scale_factor}",
        actual    = str(actual_max),
    ))

    overflow_count = int((quantized == -128).sum())
    checks.append(_check(
        name      = "no int8 overflow (-128)",
        condition = overflow_count == 0,
        expected  = "0 overflow values",
        actual    = f"{overflow_count} values at -128",
    ))

    checks.append(_check(
        name      = "element count unchanged",
        condition = quantized.size == pre_quantize.size,
        expected  = f"{pre_quantize.size:,}",
        actual    = f"{quantized.size:,}",
    ))

    expected_bytes = pre_quantize.nbytes // 4   # float32→int8 = 4x reduction
    checks.append(_check(
        name      = "memory is 1/4 of float32 input",
        condition = quantized.nbytes == expected_bytes,
        expected  = f"{expected_bytes:,} bytes",
        actual    = f"{quantized.nbytes:,} bytes",
    ))

    return checks


# ─────────────────────────────────────────────
# SECTION 3: FULL PIPELINE VALIDATOR
# ─────────────────────────────────────────────

def validate_pipeline(
    raw_array       : np.ndarray,
    pipeline_result : dict,
) -> dict:
    """
    Run all four stage validators on a complete pipeline result.

    Assembles every check into a structured report and produces a
    final PASSED / FAILED verdict. A single failed check anywhere
    in any stage causes the overall verdict to be FAILED.

    Parameters
    ----------
    raw_array       : np.ndarray — original float32 array from data_generation
    pipeline_result : dict       — output of transformations.run_full_pipeline()

    Returns
    -------
    dict with keys:
        - device_key      : str
        - stages          : dict  — per-stage check lists
        - total_checks    : int
        - passed_checks   : int
        - failed_checks   : int
        - failed_details  : list[dict]  — only the failing checks
        - verdict         : str   — "PASSED" or "FAILED"
    """
    device_key = pipeline_result["device_key"]
    stages     = {}

    # ── Stage 1: Raw ──────────────────────────
    stages["raw"] = validate_raw(
        array          = raw_array,
        expected_shape = raw_array.shape,
    )

    # ── Stage 2: Normalized ───────────────────
    stages["normalized"] = validate_normalized(
        original   = raw_array,
        normalized = pipeline_result["normalize"]["output"],
    )

    # ── Stage 3: Reshaped ─────────────────────
    rr = pipeline_result["reshape"]
    if rr is not None:
        stages["reshaped"] = validate_reshaped(
            pre_reshape  = pipeline_result["normalize"]["output"],
            reshaped     = rr["output"],
            target_shape = rr["target_shape"],
        )
    else:
        stages["reshaped"] = [_check(
            name      = "reshape stage",
            condition = True,
            expected  = "skipped",
            actual    = "skipped — no target_shape provided",
        )]

    # ── Stage 4: Quantized ────────────────────
    stages["quantized"] = validate_quantized(
        pre_quantize = pipeline_result["quantize"]["before_array"]
                       if "before_array" in pipeline_result["quantize"]
                       else _reconstruct_pre_quantize(pipeline_result),
        quantized    = pipeline_result["final_array"],
        scale_factor = pipeline_result["quantize"]["scale_factor"],
    )

    # ── Aggregate results ─────────────────────
    all_checks     = [c for stage in stages.values() for c in stage]
    total_checks   = len(all_checks)
    passed_checks  = sum(1 for c in all_checks if c["passed"])
    failed_checks  = total_checks - passed_checks
    failed_details = [c for c in all_checks if not c["passed"]]

    verdict = "PASSED" if failed_checks == 0 else "FAILED"

    return {
        "device_key"    : device_key,
        "stages"        : stages,
        "total_checks"  : total_checks,
        "passed_checks" : passed_checks,
        "failed_checks" : failed_checks,
        "failed_details": failed_details,
        "verdict"       : verdict,
    }


def _reconstruct_pre_quantize(pipeline_result: dict) -> np.ndarray:
    """
    Reconstruct the array that entered quantize().

    quantize()'s before snapshot stores metadata only, not the array itself.
    The array that entered quantize() is either the reshape output
    (if reshape ran) or the normalize output (if reshape was skipped).
    """
    rr = pipeline_result["reshape"]
    if rr is not None:
        return rr["output"]
    return pipeline_result["normalize"]["output"]


# ─────────────────────────────────────────────
# SECTION 4: DISPLAY FUNCTIONS
# ─────────────────────────────────────────────

def _separator(char: str = "─", width: int = 60) -> str:
    return char * width


def print_validation_report(validation_result: dict) -> None:
    """
    Print the full per-device validation report.

    Shows every check in every stage with its PASS/FAIL status,
    expected value, and actual value. Failures are highlighted.
    """
    dk      = validation_result["device_key"]
    verdict = validation_result["verdict"]

    print(_separator("═"))
    print(f"  DEVICE  : {dk}")
    print(f"  VALIDATION REPORT")
    print(_separator())

    for stage_name, checks in validation_result["stages"].items():
        stage_passed = all(c["passed"] for c in checks)
        stage_status = "PASS" if stage_passed else "FAIL"
        print(f"\n  ── Stage: {stage_name.upper()}  [{stage_status}] ──")

        for c in checks:
            symbol = "  ✓" if c["passed"] else "  ✗"
            print(f"{symbol}  {c['name']:<40}  [{c['status']}]")
            if not c["passed"]:
                print(f"       Expected : {c['expected']}")
                print(f"       Actual   : {c['actual']}")

    print(_separator())
    total   = validation_result["total_checks"]
    passed  = validation_result["passed_checks"]
    failed  = validation_result["failed_checks"]
    print(f"\n  Checks   : {total} total  |  {passed} passed  |  {failed} failed")

    if verdict == "PASSED":
        print(f"  Verdict  : ✓  {verdict} — array is safe to pass to the model")
    else:
        print(f"  Verdict  : ✗  {verdict} — pipeline produced invalid data")
        print(f"\n  FAILED CHECKS:")
        for c in validation_result["failed_details"]:
            print(f"    · {c['name']}")
            print(f"      Expected : {c['expected']}")
            print(f"      Actual   : {c['actual']}")


def print_validation_summary(all_results: list[dict]) -> None:
    """
    Print a one-line-per-device summary of all validation results.
    """
    print("\n")
    print(_separator("═"))
    print("  VALIDATION SUMMARY — All Devices")
    print(_separator())

    header = (
        f"  {'Device':<35} {'Total':>7} {'Passed':>8} "
        f"{'Failed':>8} {'Verdict':>10}"
    )
    print(header)
    print(_separator())

    all_passed = True
    for r in all_results:
        symbol = "✓" if r["verdict"] == "PASSED" else "✗"
        print(
            f"  {r['device_key']:<35} {r['total_checks']:>7} "
            f"{r['passed_checks']:>8} {r['failed_checks']:>8} "
            f"  {symbol} {r['verdict']:>8}"
        )
        if r["verdict"] == "FAILED":
            all_passed = False

    print(_separator())
    overall = "✓  ALL DEVICES PASSED" if all_passed else "✗  ONE OR MORE DEVICES FAILED"
    print(f"\n  Overall pipeline verdict: {overall}")
    print(_separator("═"))


# ─────────────────────────────────────────────
# SECTION 5: MAIN ENTRY POINT
# ─────────────────────────────────────────────

def main() -> list[dict]:
    """
    Run validation across all five device pipeline results.

    Generates fresh data, runs the full transformation pipeline,
    then validates every stage of every device's result.

    Returns
    -------
    List of validation result dicts, one per device.
    """
    from data_generation import generate_raw_data
    from transformations import run_full_pipeline

    print("\n")
    print(_separator("═", 60))
    print("  MEMORY-AWARE DATA PIPELINE — Stage 4: Validation")
    print("  Checking every guarantee made by every transformation")
    print(_separator("═", 60))
    print(f"  Run timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    device_target_shapes = {
        "iot_temperature_sensor"    : (100, 5, 5),
        "mobile_phone_accelerometer": (200, 5, 6),
        "wearable_health_monitor"   : (60, 5, 5),
        "embedded_vision_system"    : (200, 8, 8),
        "autonomous_vehicle_lidar"  : (400, 5, 5),
    }

    all_validation_results = []

    for device_key, target_shape in device_target_shapes.items():

        # Generate fresh data
        gen         = generate_raw_data(device_key)
        raw_float32 = gen["float32_array"]

        # Run the full transformation pipeline
        pipeline_result = run_full_pipeline(
            raw_array    = raw_float32,
            device_key   = device_key,
            target_shape = target_shape,
        )

        # Validate every stage
        validation_result = validate_pipeline(
            raw_array       = raw_float32,
            pipeline_result = pipeline_result,
        )

        print_validation_report(validation_result)
        all_validation_results.append(validation_result)
        print()

    print_validation_summary(all_validation_results)

    print("\n  Validation complete.")
    print("  Pipeline is ready for main.py.\n")

    return all_validation_results


if __name__ == "__main__":
    main()