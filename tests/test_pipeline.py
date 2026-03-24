"""
test_pipeline.py
================
Memory-Aware Data Pipeline for Edge AI
---------------------------------------
Module: Unit & Integration Tests

Real-World Context:
    Tests are not optional in production systems. They exist because
    code that works correctly today can break tomorrow — when a
    dependency is updated, when a new device type is added, when
    someone modifies a transformation function without realising it
    changes a downstream guarantee.

    Tests document exactly what a function is supposed to do, then
    verify it automatically. Every time the codebase changes, the
    tests run and confirm that the guarantees still hold. If they do
    not, the test fails immediately and the engineer knows exactly
    what broke before the code reaches a device.

    This file uses Python's built-in `unittest` framework — the
    standard testing library that ships with Python. No extra
    installation is required.

Test Strategy:
    This file contains two categories of tests:

    1. Unit Tests — test one function in isolation with controlled input.
       The input is constructed manually so the expected output is known
       exactly before the function runs. The test then checks whether the
       actual output matches.

    2. Integration Tests — test the full pipeline end to end, from raw
       data generation through to the final int8 array. These confirm
       that all four modules work correctly when connected together.

    Additionally, each transformation is tested with deliberately broken
    input — wrong dtype, wrong shape, values out of range — to confirm
    that the functions detect and reject bad data rather than silently
    producing incorrect output.

How to Run:
    From the project root directory (memory_aware_pipeline/):

        python -m pytest tests/test_pipeline.py -v

    Or with Python's built-in runner:

        python tests/test_pipeline.py

Pipeline Position:
    data_generation.py  ──►  transformations.py  ──►  memory_analysis.py
                         ──►  validation.py       ──►  main.py
                         ──►  [tests/test_pipeline.py]
"""

import sys
import os
import unittest
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
# Add the src/ directory to Python's module search path so the test file
# can import from data_generation, transformations, memory_analysis, validation
# regardless of where the test is run from.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_generation import generate_raw_data, inspect_array, DEVICE_CONFIGS
from transformations  import normalize, reshape, quantize, run_full_pipeline
from memory_analysis  import build_stage_ledger, check_ram_fitness, DEVICE_RAM_BUDGETS
from validation       import (
    validate_raw,
    validate_normalized,
    validate_reshaped,
    validate_quantized,
    validate_pipeline,
)


# ═════════════════════════════════════════════
# TEST CLASS 1: DATA GENERATION
# ═════════════════════════════════════════════

class TestDataGeneration(unittest.TestCase):
    """
    Unit tests for data_generation.generate_raw_data().

    Each test constructs a known input (a device_key), calls the function,
    and asserts that the output meets every structural guarantee the function
    is supposed to provide.
    """

    def test_output_keys_present(self):
        """
        generate_raw_data() must return a dict containing all required keys.
        Missing keys would cause KeyError failures in every downstream module.
        """
        result = generate_raw_data("iot_temperature_sensor", seed=42)
        required_keys = {
            "device_key", "description", "default_array",
            "float32_array", "seed_used"
        }
        self.assertTrue(
            required_keys.issubset(result.keys()),
            msg=f"Missing keys: {required_keys - result.keys()}"
        )

    def test_default_array_dtype_is_float64(self):
        """
        The default array must be float64 — the native NumPy dtype.
        This is the unmodified raw output before any dtype optimisation.
        """
        result = generate_raw_data("iot_temperature_sensor", seed=42)
        self.assertEqual(
            result["default_array"].dtype,
            np.float64,
            msg="default_array dtype must be float64"
        )

    def test_float32_array_dtype_is_float32(self):
        """
        The float32 array must be float32 — the edge-AI-ready dtype.
        This is the array passed to transformations.py.
        """
        result = generate_raw_data("iot_temperature_sensor", seed=42)
        self.assertEqual(
            result["float32_array"].dtype,
            np.float32,
            msg="float32_array dtype must be float32"
        )

    def test_shape_matches_device_config(self):
        """
        The generated array shape must match DEVICE_CONFIGS exactly.
        If shape is wrong, every downstream reshape and model input will fail.
        """
        for device_key, config in DEVICE_CONFIGS.items():
            with self.subTest(device=device_key):
                result = generate_raw_data(device_key, seed=0)
                expected_shape = (config["n_samples"], config["n_features"])
                self.assertEqual(
                    result["float32_array"].shape,
                    expected_shape,
                    msg=f"{device_key}: expected shape {expected_shape}, "
                        f"got {result['float32_array'].shape}"
                )

    def test_values_within_device_range(self):
        """
        All generated values must fall within the device's configured range.
        Values outside this range are not realistic sensor readings.
        """
        for device_key, config in DEVICE_CONFIGS.items():
            with self.subTest(device=device_key):
                result  = generate_raw_data(device_key, seed=1)
                arr     = result["float32_array"]
                low, high = config["value_range"]
                self.assertGreaterEqual(
                    float(arr.min()), low - 1e-3,
                    msg=f"{device_key}: value below range minimum {low}"
                )
                self.assertLessEqual(
                    float(arr.max()), high + 1e-3,
                    msg=f"{device_key}: value above range maximum {high}"
                )

    def test_fixed_seed_produces_identical_arrays(self):
        """
        The same seed must produce the exact same array every time.
        This reproducibility property is required for debugging and testing.
        """
        r1 = generate_raw_data("wearable_health_monitor", seed=99)
        r2 = generate_raw_data("wearable_health_monitor", seed=99)
        np.testing.assert_array_equal(
            r1["float32_array"],
            r2["float32_array"],
            err_msg="Same seed produced different arrays — reproducibility broken"
        )

    def test_different_seeds_produce_different_arrays(self):
        """
        Different seeds must produce different arrays.
        If all seeds produce the same output, the randomness mechanism is broken.
        """
        r1 = generate_raw_data("iot_temperature_sensor", seed=1)
        r2 = generate_raw_data("iot_temperature_sensor", seed=2)
        self.assertFalse(
            np.array_equal(r1["float32_array"], r2["float32_array"]),
            msg="Different seeds produced identical arrays — seed has no effect"
        )

    def test_no_nan_or_inf_in_output(self):
        """
        Generated arrays must contain no NaN or Inf values.
        These values propagate silently through all arithmetic and corrupt results.
        """
        for device_key in DEVICE_CONFIGS:
            with self.subTest(device=device_key):
                result = generate_raw_data(device_key, seed=7)
                arr    = result["float32_array"]
                self.assertFalse(
                    np.isnan(arr).any(),
                    msg=f"{device_key}: NaN values found in generated array"
                )
                self.assertFalse(
                    np.isinf(arr).any(),
                    msg=f"{device_key}: Inf values found in generated array"
                )

    def test_invalid_device_key_raises_value_error(self):
        """
        An unrecognised device_key must raise ValueError, not KeyError or crash.
        Clear error messages prevent silent failures in production loops.
        """
        with self.assertRaises(ValueError):
            generate_raw_data("nonexistent_device_xyz", seed=0)

    def test_inspect_array_returns_correct_fields(self):
        """
        inspect_array() must return all required fields with correct types.
        """
        result  = generate_raw_data("iot_temperature_sensor", seed=42)
        profile = inspect_array(result["float32_array"], label="test")
        required = {"label", "dtype", "shape", "ndim", "size",
                    "itemsize", "total_bytes", "total_kb", "total_mb"}
        self.assertTrue(required.issubset(profile.keys()))
        self.assertEqual(profile["ndim"],  2)
        self.assertGreater(profile["total_bytes"], 0)


# ═════════════════════════════════════════════
# TEST CLASS 2: NORMALIZE
# ═════════════════════════════════════════════

class TestNormalize(unittest.TestCase):
    """
    Unit tests for transformations.normalize().

    Uses manually constructed arrays with known min/max values so the
    expected normalized output can be computed and verified exactly.
    """

    def setUp(self):
        """
        Create a controlled test array before each test.
        Values are chosen so the expected normalised output is trivial to compute.

        Column 0: [0, 50, 100]  → range 100  → normalised: [0.0, 0.5, 1.0]
        Column 1: [10, 10, 10]  → range 0    → zero variance column
        """
        self.array = np.array(
            [[0.0,  10.0],
             [50.0, 10.0],
             [100.0, 10.0]],
            dtype=np.float32
        )
        self.result = normalize(self.array)

    def test_output_dtype_is_float32(self):
        """Normalization must not change the dtype."""
        self.assertEqual(self.result["output"].dtype, np.float32)

    def test_output_shape_unchanged(self):
        """Normalization must not change the array shape."""
        self.assertEqual(self.result["output"].shape, self.array.shape)

    def test_values_in_range_zero_to_one(self):
        """All output values must be within [0.0, 1.0]."""
        out = self.result["output"]
        self.assertGreaterEqual(float(out.min()), 0.0 - 1e-6)
        self.assertLessEqual(float(out.max()),    1.0 + 1e-6)

    def test_known_column_normalisation_values(self):
        """
        Column 0 has range [0, 100]. Expected normalised values: [0.0, 0.5, 1.0].
        This verifies the min-max formula is applied correctly.
        """
        out = self.result["output"]
        np.testing.assert_allclose(
            out[:, 0], [0.0, 0.5, 1.0], atol=1e-5,
            err_msg="Column 0 normalised values do not match expected"
        )

    def test_zero_variance_column_becomes_zero(self):
        """
        A column where all values are identical has zero range.
        Division by zero must be handled — the column should become 0.0.
        """
        out = self.result["output"]
        np.testing.assert_allclose(
            out[:, 1], [0.0, 0.0, 0.0], atol=1e-5,
            err_msg="Zero-variance column was not handled correctly"
        )

    def test_no_nan_or_inf_in_output(self):
        """Normalization must not introduce NaN or Inf — especially in zero-range columns."""
        out = self.result["output"]
        self.assertFalse(np.isnan(out).any(), msg="NaN found after normalize()")
        self.assertFalse(np.isinf(out).any(), msg="Inf found after normalize()")

    def test_memory_snapshot_keys_present(self):
        """Result dict must contain before and after memory snapshots."""
        self.assertIn("before", self.result)
        self.assertIn("after",  self.result)
        self.assertIn("total_bytes", self.result["before"])
        self.assertIn("total_bytes", self.result["after"])

    def test_memory_size_unchanged_after_normalize(self):
        """
        Normalization changes values but not dtype or shape.
        Memory footprint must be identical before and after.
        """
        self.assertEqual(
            self.result["before"]["total_bytes"],
            self.result["after"]["total_bytes"],
            msg="normalize() changed memory size — unexpected"
        )

    def test_all_five_devices_normalize_without_error(self):
        """
        normalize() must run without error on every device's float32 array.
        This is a smoke test — if it raises, something is fundamentally broken.
        """
        for device_key in DEVICE_CONFIGS:
            with self.subTest(device=device_key):
                gen    = generate_raw_data(device_key, seed=42)
                result = normalize(gen["float32_array"])
                self.assertIn("output", result)
                self.assertEqual(result["output"].dtype, np.float32)


# ═════════════════════════════════════════════
# TEST CLASS 3: RESHAPE
# ═════════════════════════════════════════════

class TestReshape(unittest.TestCase):
    """
    Unit tests for transformations.reshape().
    """

    def setUp(self):
        """Create a (12, 4) float32 array — 48 total elements."""
        self.array = np.arange(48, dtype=np.float32).reshape(12, 4)

    def test_valid_reshape_produces_correct_shape(self):
        """A valid reshape must produce the exact target shape."""
        result = reshape(self.array, (6, 2, 4))
        self.assertEqual(result["output"].shape, (6, 2, 4))

    def test_element_count_preserved(self):
        """Total number of elements must be identical before and after."""
        result = reshape(self.array, (6, 2, 4))
        self.assertEqual(result["output"].size, self.array.size)

    def test_values_unchanged_by_reshape(self):
        """
        Reshape must not alter any values. The flattened output must
        equal the flattened input in the same order.
        """
        result = reshape(self.array, (6, 2, 4))
        np.testing.assert_array_equal(
            result["output"].flatten(),
            self.array.flatten(),
            err_msg="Values changed during reshape"
        )

    def test_dtype_unchanged_by_reshape(self):
        """Reshape must not change the dtype."""
        result = reshape(self.array, (6, 2, 4))
        self.assertEqual(result["output"].dtype, self.array.dtype)

    def test_bytes_unchanged_by_reshape(self):
        """
        Total bytes must be identical before and after.
        Reshape returns a view — no data is copied, no memory is added.
        """
        result = reshape(self.array, (6, 2, 4))
        self.assertEqual(result["output"].nbytes, self.array.nbytes)

    def test_invalid_shape_raises_value_error(self):
        """
        A target shape whose element count does not match the input
        must raise ValueError with a clear message — not a NumPy crash.
        """
        with self.assertRaises(ValueError):
            reshape(self.array, (7, 7))   # 49 ≠ 48

    def test_result_dict_contains_required_keys(self):
        """Result dict must contain all required keys."""
        result   = reshape(self.array, (6, 2, 4))
        required = {"output", "before", "after", "original_shape", "target_shape"}
        self.assertTrue(required.issubset(result.keys()))

    def test_flatten_reshape(self):
        """Reshaping to a 1D array (flattening) must work correctly."""
        result = reshape(self.array, (48,))
        self.assertEqual(result["output"].shape, (48,))
        self.assertEqual(result["output"].size,  48)


# ═════════════════════════════════════════════
# TEST CLASS 4: QUANTIZE
# ═════════════════════════════════════════════

class TestQuantize(unittest.TestCase):
    """
    Unit tests for transformations.quantize().
    """

    def setUp(self):
        """
        Create a normalized float32 array with known values.
        0.0 → 0, 0.5 → 64 (round(63.5)=64), 1.0 → 127
        """
        self.array = np.array(
            [[0.0, 0.5, 1.0],
             [0.25, 0.75, 0.0]],
            dtype=np.float32
        )
        self.result = quantize(self.array)

    def test_output_dtype_is_int8(self):
        """Quantized array must have dtype int8."""
        self.assertEqual(self.result["output"].dtype, np.int8)

    def test_output_shape_unchanged(self):
        """Quantization must not change the array shape."""
        self.assertEqual(self.result["output"].shape, self.array.shape)

    def test_memory_is_quarter_of_input(self):
        """
        int8 uses 1 byte per element, float32 uses 4.
        Output memory must be exactly 1/4 of input memory.
        """
        self.assertEqual(
            self.result["output"].nbytes,
            self.array.nbytes // 4
        )

    def test_known_quantized_values(self):
        """
        Verify exact quantized values for known inputs.
        0.0 × 127 = 0.0   → round → 0
        0.5 × 127 = 63.5  → round → 64
        1.0 × 127 = 127.0 → round → 127
        """
        out = self.result["output"]
        self.assertEqual(int(out[0, 0]),  0)
        self.assertEqual(int(out[0, 1]), 64)
        self.assertEqual(int(out[0, 2]), 127)

    def test_all_values_within_int8_range(self):
        """All quantized values must be within int8's valid range [-128, 127]."""
        out = self.result["output"]
        self.assertGreaterEqual(int(out.min()), -128)
        self.assertLessEqual(   int(out.max()),  127)

    def test_all_values_non_negative(self):
        """
        Our scale maps [0.0, 1.0] → [0, 127].
        No value should be negative — negative values signal a bug in normalize().
        """
        self.assertGreaterEqual(int(self.result["output"].min()), 0)

    def test_unnormalized_input_raises_value_error(self):
        """
        quantize() must reject input with values outside [0.0, 1.0].
        Un-normalized data would overflow int8 silently without this check.
        """
        bad_array = np.array([[0.0, 5.0, 100.0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            quantize(bad_array)

    def test_result_dict_contains_required_keys(self):
        """Result dict must contain all required keys."""
        required = {
            "output", "before", "after", "scale_factor",
            "max_error", "bytes_saved", "pct_reduction"
        }
        self.assertTrue(required.issubset(self.result.keys()))

    def test_pct_reduction_is_75(self):
        """
        float32 → int8 always reduces memory by exactly 75%.
        If this is not 75%, the dtype conversion did not work correctly.
        """
        self.assertAlmostEqual(self.result["pct_reduction"], 75.0, places=1)


# ═════════════════════════════════════════════
# TEST CLASS 5: MEMORY ANALYSIS
# ═════════════════════════════════════════════

class TestMemoryAnalysis(unittest.TestCase):
    """
    Unit tests for memory_analysis functions.
    """

    def setUp(self):
        """Run the full pipeline for one device to use in memory analysis tests."""
        gen = generate_raw_data("iot_temperature_sensor", seed=42)
        self.pipeline_result = run_full_pipeline(
            raw_array    = gen["float32_array"],
            device_key   = "iot_temperature_sensor",
            target_shape = (100, 5, 5),
        )

    def test_stage_ledger_has_correct_number_of_entries(self):
        """
        The ledger must have one entry per transformation stage.
        With reshape: 4 entries (float64→float32, normalize, reshape, quantize).
        """
        ledger = build_stage_ledger(self.pipeline_result)
        self.assertEqual(len(ledger), 4)

    def test_stage_ledger_entries_have_required_keys(self):
        """Every ledger entry must contain all required keys."""
        ledger   = build_stage_ledger(self.pipeline_result)
        required = {
            "stage_name", "before_bytes", "after_bytes",
            "delta_bytes", "pct_change", "mechanism"
        }
        for entry in ledger:
            with self.subTest(stage=entry["stage_name"]):
                self.assertTrue(required.issubset(entry.keys()))

    def test_quantize_stage_shows_memory_reduction(self):
        """
        The quantize ledger entry must show a negative delta_bytes
        (memory was saved, not added).
        """
        ledger = build_stage_ledger(self.pipeline_result)
        quant_entry = next(
            e for e in ledger if "quantize" in e["stage_name"]
        )
        self.assertLess(
            quant_entry["delta_bytes"], 0,
            msg="Quantize stage must reduce memory (negative delta)"
        )

    def test_reshape_stage_shows_zero_delta(self):
        """
        The reshape ledger entry must show zero delta_bytes.
        Reshape is a view — no bytes are added or removed.
        """
        ledger = build_stage_ledger(self.pipeline_result)
        reshape_entry = next(
            (e for e in ledger if "reshape" in e["stage_name"]), None
        )
        if reshape_entry is not None:
            self.assertEqual(
                reshape_entry["delta_bytes"], 0,
                msg="Reshape must have zero memory delta"
            )

    def test_ram_fitness_returns_all_devices(self):
        """check_ram_fitness() must return a result for every device in DEVICE_RAM_BUDGETS."""
        final_bytes = self.pipeline_result["total_bytes_final"]
        fitness     = check_ram_fitness(final_bytes, "iot_temperature_sensor")
        self.assertEqual(set(fitness.keys()), set(DEVICE_RAM_BUDGETS.keys()))

    def test_ram_fitness_large_device_always_fits(self):
        """
        A Raspberry Pi Zero with 512 MB RAM must always fit any array
        produced by this pipeline. If it does not, something is seriously wrong.
        """
        final_bytes = self.pipeline_result["total_bytes_final"]
        fitness     = check_ram_fitness(final_bytes, "iot_temperature_sensor")
        self.assertTrue(
            fitness["Raspberry Pi Zero 2W"]["fits"],
            msg="Final array does not fit in 512 MB — unexpected"
        )

    def test_arduino_does_not_fit(self):
        """
        An Arduino Uno has 2 KB of RAM. No pipeline array should fit there.
        If it does, our array sizes are unrealistically small.
        """
        final_bytes = self.pipeline_result["total_bytes_final"]
        fitness     = check_ram_fitness(final_bytes, "iot_temperature_sensor")
        self.assertFalse(
            fitness["Arduino Uno (ATmega328P)"]["fits"],
            msg="Array fits in 2 KB Arduino — check pipeline array sizes"
        )


# ═════════════════════════════════════════════
# TEST CLASS 6: VALIDATION MODULE
# ═════════════════════════════════════════════

class TestValidation(unittest.TestCase):
    """
    Unit tests for validation.py functions.

    These tests verify that the validators correctly detect both valid
    and deliberately corrupted arrays.
    """

    def setUp(self):
        """Create controlled test arrays for each validation stage."""
        self.raw = np.array(
            [[10.0, 20.0, 30.0],
             [40.0, 50.0, 60.0]],
            dtype=np.float32
        )
        self.normalized = np.array(
            [[0.0, 0.0, 0.0],
             [1.0, 1.0, 1.0]],
            dtype=np.float32
        )
        self.quantized = np.array(
            [[0, 0, 0],
             [127, 127, 127]],
            dtype=np.int8
        )

    def test_validate_raw_passes_for_valid_array(self):
        """A clean, correctly shaped float32 array must pass all raw checks."""
        checks = validate_raw(self.raw, expected_shape=(2, 3))
        failed = [c for c in checks if not c["passed"]]
        self.assertEqual(len(failed), 0, msg=f"Unexpected failures: {failed}")

    def test_validate_raw_fails_for_nan(self):
        """An array containing NaN must fail the NaN check."""
        bad = self.raw.copy()
        bad[0, 0] = np.nan
        checks = validate_raw(bad, expected_shape=(2, 3))
        nan_check = next(c for c in checks if "NaN" in c["name"])
        self.assertFalse(nan_check["passed"])

    def test_validate_raw_fails_for_inf(self):
        """An array containing Inf must fail the Inf check."""
        bad = self.raw.copy()
        bad[1, 1] = np.inf
        checks = validate_raw(bad, expected_shape=(2, 3))
        inf_check = next(c for c in checks if "Inf" in c["name"])
        self.assertFalse(inf_check["passed"])

    def test_validate_raw_fails_for_wrong_shape(self):
        """An array with wrong shape must fail the shape check."""
        checks = validate_raw(self.raw, expected_shape=(5, 5))
        shape_check = next(c for c in checks if "shape" in c["name"])
        self.assertFalse(shape_check["passed"])

    def test_validate_normalized_passes_for_valid_array(self):
        """A correctly normalized array must pass all normalization checks."""
        checks = validate_normalized(self.raw, self.normalized)
        failed = [c for c in checks if not c["passed"]]
        self.assertEqual(len(failed), 0, msg=f"Unexpected failures: {failed}")

    def test_validate_normalized_fails_for_out_of_range(self):
        """An array with values above 1.0 must fail the max-value check."""
        bad = np.array([[0.0, 2.0], [0.5, 0.8]], dtype=np.float32)
        raw = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        checks = validate_normalized(raw, bad)
        max_check = next(c for c in checks if "max" in c["name"])
        self.assertFalse(max_check["passed"])

    def test_validate_reshaped_passes_for_valid_reshape(self):
        """A correctly reshaped array must pass all reshape checks."""
        original = np.arange(12, dtype=np.float32).reshape(4, 3)
        reshaped = original.reshape(2, 6)
        checks   = validate_reshaped(original, reshaped, target_shape=(2, 6))
        failed   = [c for c in checks if not c["passed"]]
        self.assertEqual(len(failed), 0)

    def test_validate_reshaped_fails_for_wrong_shape(self):
        """If the reshaped array does not match target_shape, the check must fail."""
        original = np.arange(12, dtype=np.float32).reshape(4, 3)
        reshaped = original.reshape(2, 6)
        checks   = validate_reshaped(original, reshaped, target_shape=(3, 4))
        shape_check = next(c for c in checks if "shape matches" in c["name"])
        self.assertFalse(shape_check["passed"])

    def test_validate_quantized_passes_for_valid_array(self):
        """A correctly quantized int8 array must pass all quantization checks."""
        checks = validate_quantized(self.normalized, self.quantized)
        failed = [c for c in checks if not c["passed"]]
        self.assertEqual(len(failed), 0, msg=f"Unexpected failures: {failed}")

    def test_validate_quantized_fails_for_wrong_dtype(self):
        """An array with dtype other than int8 must fail the dtype check."""
        bad    = self.quantized.astype(np.int16)
        checks = validate_quantized(self.normalized, bad)
        dtype_check = next(c for c in checks if "dtype" in c["name"])
        self.assertFalse(dtype_check["passed"])

    def test_validate_quantized_fails_for_overflow(self):
        """
        A value of -128 in the quantized array signals int8 overflow.
        This check must detect and flag it.
        """
        bad       = self.quantized.copy()
        bad[0, 0] = -128
        checks    = validate_quantized(self.normalized, bad)
        overflow_check = next(c for c in checks if "overflow" in c["name"])
        self.assertFalse(overflow_check["passed"])


# ═════════════════════════════════════════════
# TEST CLASS 7: INTEGRATION TESTS
# ═════════════════════════════════════════════

class TestFullPipelineIntegration(unittest.TestCase):
    """
    Integration tests for the complete pipeline.

    These tests run the full chain — data_generation → transformations →
    validation — and confirm the end-to-end result is correct. They do not
    test individual functions in isolation; they test that all the pieces
    work correctly when connected together.
    """

    def test_full_pipeline_passes_validation_all_devices(self):
        """
        The complete pipeline must produce a PASSED validation verdict
        for every one of the five device types.

        This is the single most important test in the file. If this fails,
        the pipeline is producing data that an AI model cannot safely use.
        """
        device_target_shapes = {
            "iot_temperature_sensor"    : (100, 5, 5),
            "mobile_phone_accelerometer": (200, 5, 6),
            "wearable_health_monitor"   : (60, 5, 5),
            "embedded_vision_system"    : (200, 8, 8),
            "autonomous_vehicle_lidar"  : (400, 5, 5),
        }

        for device_key, target_shape in device_target_shapes.items():
            with self.subTest(device=device_key):
                gen    = generate_raw_data(device_key, seed=42)
                result = run_full_pipeline(
                    raw_array    = gen["float32_array"],
                    device_key   = device_key,
                    target_shape = target_shape,
                )
                validation = validate_pipeline(
                    raw_array       = gen["float32_array"],
                    pipeline_result = result,
                )
                self.assertEqual(
                    validation["verdict"],
                    "PASSED",
                    msg=(
                        f"{device_key} pipeline FAILED validation.\n"
                        f"Failed checks: {validation['failed_details']}"
                    )
                )

    def test_final_array_dtype_is_int8(self):
        """The final array delivered to the model must always be int8."""
        gen    = generate_raw_data("embedded_vision_system", seed=42)
        result = run_full_pipeline(
            raw_array    = gen["float32_array"],
            device_key   = "embedded_vision_system",
            target_shape = (200, 8, 8),
        )
        self.assertEqual(result["final_array"].dtype, np.int8)

    def test_total_memory_reduction_is_75_percent(self):
        """
        The full pipeline must reduce memory by 75%.
        float32 (4 bytes) → int8 (1 byte) = exactly 75% reduction.
        """
        gen    = generate_raw_data("iot_temperature_sensor", seed=42)
        result = run_full_pipeline(
            raw_array    = gen["float32_array"],
            device_key   = "iot_temperature_sensor",
            target_shape = (100, 5, 5),
        )
        self.assertAlmostEqual(
            result["total_pct_reduction"], 75.0, places=1,
            msg="Full pipeline did not achieve expected 75% memory reduction"
        )

    def test_pipeline_is_deterministic_with_fixed_seed(self):
        """
        Two pipeline runs with the same seed must produce identical final arrays.
        Non-determinism would make debugging and testing unreliable.
        """
        def run(seed):
            gen = generate_raw_data("wearable_health_monitor", seed=seed)
            return run_full_pipeline(
                raw_array    = gen["float32_array"],
                device_key   = "wearable_health_monitor",
                target_shape = (60, 5, 5),
            )

        r1 = run(seed=55)
        r2 = run(seed=55)
        np.testing.assert_array_equal(
            r1["final_array"],
            r2["final_array"],
            err_msg="Pipeline is not deterministic with fixed seed"
        )

    def test_pipeline_produces_different_output_on_different_seeds(self):
        """
        Two pipeline runs with different seeds must produce different output.
        """
        def run(seed):
            gen = generate_raw_data("iot_temperature_sensor", seed=seed)
            return run_full_pipeline(
                raw_array    = gen["float32_array"],
                device_key   = "iot_temperature_sensor",
                target_shape = (100, 5, 5),
            )

        r1 = run(seed=10)
        r2 = run(seed=20)
        self.assertFalse(
            np.array_equal(r1["final_array"], r2["final_array"]),
            msg="Different seeds produced identical pipeline outputs"
        )


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # verbosity=2 prints each test's name and result individually.
    # This makes it easy to see exactly which tests passed and which failed.
    unittest.main(verbosity=2)