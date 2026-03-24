# Memory-Aware Data Pipeline for Edge AI

*A NumPy-Based Educational Project*  
*Documentation and Technical Reference*

---

## Table of Contents

1. [The Problem This Project Addresses](#1-the-problem-this-project-addresses)
2. [What Edge AI Means](#2-what-edge-ai-means)
3. [Project Structure](#3-project-structure)
4. [How the Pipeline Works — Overview](#4-how-the-pipeline-works--overview)
5. [The Five Simulated Devices](#5-the-five-simulated-devices)
6. [Stage 1 — Data Generation](#6-stage-1--data-generation)
7. [Stage 2 — Transformations](#7-stage-2--transformations)
8. [Stage 3 — Memory Analysis](#8-stage-3--memory-analysis)
9. [Stage 4 — Validation](#9-stage-4--validation)
10. [NumPy Concepts Used in This Project](#10-numpy-concepts-used-in-this-project)
11. [Real Hardware RAM Budgets](#11-real-hardware-ram-budgets)
12. [Installation and Usage](#12-installation-and-usage)
13. [Running the Tests](#13-running-the-tests)
14. [What You Learn From This Project](#14-what-you-learn-from-this-project)
15. [License](#15-license)

---

## 1. The Problem This Project Addresses

AI models don't work alone. Every model needs a data pipeline which is a set of steps that takes raw input and converts it into a format the model can actually use. On a regular computer or server, this is not a big deal because Servers have gigabytes of memory, fast processors, and steady power. A sloppy pipeline on a server just runs a bit slower.

But on a small device, like a sensor on a factory machine, a microcontroller, or a wearable health tracker — the situation is completely different. These devices might have just 192 KB of memory which about 200 times less than a basic laptop. If the data going into the model is too large, the wrong shape, or stored as the wrong type, the system doesn't slow down. It stops completely.

There are three ways this goes wrong in real deployments:

| What Goes Wrong | Why It Happens | What You See |
|---|---|---|
| Memory crash | Array is too large for the device's RAM | System halts before any inference happens |
| Slow inference | Wrong data type on hardware built for integers | Predictions take 4 to 8 times longer |
| Model rejection | Array shape doesn't match the model's input layer | Model throws a dimension error and stops |

This project builds a pipeline that deals with all three of these problems directly. Every step is tracked and Memory is measured before and after each operation. Data types are chosen based on what the hardware can handle. And the final array is checked against the exact shape the model needs.

---

## 2. What Edge AI Means

The word "edge" in edge AI refers to location. When an AI model runs at the edge, it runs on the device collecting the data and not on a distant server. The device processes its own data and makes its own decisions locally.

This matters in three situations. First, when there's no reliable network connection, example is a factory floor sensor or a remote weather station can't always send data to a server. Second, when speed is critical, a self-driving car's obstacle detector can't wait 200 milliseconds for a server round trip. Third, when privacy is required a medical wearable should not be sending your heart rate data off-device.

The trade-off is that these devices are small. Here's what that looks like in practice:

```
[Physical World]
      |
      |  sensor readings
      v
[Edge Device]  <-- RAM: 2 KB to 512 MB
      |              CPU: 100 MHz to 1 GHz
      |              Power: battery / limited supply
      |
      |  inference result
      v
[Decision / Action]
```

The constraint is always the same: whatever data the pipeline produces has to fit inside whatever memory the device has. That's it. Everything in this project follows from that one requirement.

---

## 3. Project Structure

```
memory_aware_pipeline/
│
├── src/
│   ├── data_generation.py     # Stage 1: Generate synthetic sensor arrays
│   ├── transformations.py     # Stage 2: Normalize, Reshape, Quantize
│   ├── memory_analysis.py     # Stage 3: Memory ledger + RAM fitness check
│   └── validation.py          # Stage 4: Verify every transformation guarantee
│
├── tests/
│   └── test_pipeline.py       # Unit tests and integration tests
│
├── main.py                    # Runs all four stages in sequence
├── README.md
└── report.md
```

Each file in `src/` is independent. You can run any one of them on its own:

```bash
python src/data_generation.py
python src/transformations.py
python src/memory_analysis.py
python src/validation.py
python main.py                  # runs everything together
```

This separation is deliberate. Each file does one thing. When something breaks, you can run just that file to find where the problem is so you don't have to run the whole pipeline just to debug a single function.

---

## 4. How the Pipeline Works — Overview

Running `main.py` kicks off four stages in order. Here's the sequence:

```
STAGE 1 -- data_generation.py
  Generate float32 sensor arrays for 5 device types
  |
  v
STAGE 2 -- transformations.py
  normalize()  ->  reshape()  ->  quantize()
  float32 raw values become int8 model-ready arrays (75% smaller)
  |
  v
STAGE 3 -- memory_analysis.py
  Stage ledger: memory before and after every transformation
  RAM check: does the final array fit on real hardware?
  |
  v
STAGE 4 -- validation.py
  Check every guarantee made by every transformation
  Verdict: PASSED or FAILED per device
  |
  v
Final report + exit code 0 (success) or 1 (failure)
```

Each stage takes the output of the previous stage as its input. You can't skip any of them. Remove one and the chain breaks.

---

## 5. The Five Simulated Devices

This project simulates five real categories of edge hardware. Each one produces data with a different shape, different value range, and different features. Five different devices are used to appreciate the whole same pipeline accross various environments and situations

| Device | Samples | Features | Value Range | Shape After Reshape |
|---|---|---|---|---|
| `iot_temperature_sensor` | 500 | 5 | `[0.0, 100.0]` | `(100, 5, 5)` |
| `mobile_phone_accelerometer` | 1000 | 6 | `[-20.0, 20.0]` | `(200, 5, 6)` |
| `wearable_health_monitor` | 300 | 5 | `[0.0, 200.0]` | `(60, 5, 5)` |
| `embedded_vision_system` | 200 | 64 | `[0.0, 255.0]` | `(200, 8, 8)` |
| `autonomous_vehicle_lidar` | 2000 | 5 | `[0.0, 300.0]` | `(400, 5, 5)` |

What each device measures:

- **IoT sensor** — temperature, humidity, pressure, vibration, voltage
- **Accelerometer** — ax, ay, az acceleration plus roll, pitch, yaw from gyroscope
- **Health monitor** — heart rate, SpO2, skin temperature, EDA, step count
- **Vision system** — 8×8 pixel grayscale patch — 64 pixel values stored flat
- **LiDAR** — distance, azimuth, elevation, intensity, return number

Every run generates fresh random numbers for all five devices. The random seed comes from the current timestamp, so you get different values each time jsut like the same way a live sensor would produce new readings every second(this simulates it).

---

## 6. Stage 1 — Data Generation

**File:** `src/data_generation.py`

This stage generates synthetic sensor arrays using NumPy's `default_rng` random number generator. For each device, it produces two arrays:

- `default_array` — stored as `float64`, which is NumPy's default data type
- `float32_array` — the same data converted to `float32`, which is what gets passed to the next stage

### How the Random Seed Works

The seed controls what numbers the random generator produces. Same seed, same numbers. Different seed, different numbers. Here's how the pipeline picks a new seed every run:

```python
seed = int(datetime.now().timestamp() * 1000) % (2**31)
rng  = np.random.default_rng(seed)
```

`datetime.now().timestamp()` gives the current time as a decimal number — for example, `1742658442.493821`. The decimal part carries the microsecond variation between runs. Multiplying by 1000 moves that variation into the whole-number part before truncation. Without this step, two runs in the same second would get the same seed and produce identical data.

The `% (2**31)` part keeps the seed within the range NumPy accepts. NumPy's `default_rng` needs a non-negative integer below 2,147,483,648.

Why use `default_rng` instead of `np.random.seed`? Because `np.random.seed` uses one shared generator for the whole program. If two parts of your code both call `np.random`, they share state, one advancing the sequence changes what the other gets. `default_rng` creates a local, independent generator per device. They never interfere with each other.

### Array Properties the Pipeline Records

| Property | What It Tells You |
|---|---|
| `dtype` | How many bytes each element takes up |
| `shape` | How many rows and columns |
| `ndim` | How many dimensions the array has |
| `size` | Total number of elements (rows × columns) |
| `itemsize` | Bytes for one single element |
| `nbytes` | Total bytes the whole array uses in RAM |

### Memory at This Stage

Converting from `float64` to `float32` cuts memory in half. `float64` uses 8 bytes per element; `float32` uses 4. The ratio is exactly 2:1.

```
iot_temperature_sensor:
  float64  shape=(500, 5)  size=2,500  bytes=20,000  (19.53 KB)
  float32  shape=(500, 5)  size=2,500  bytes=10,000   (9.77 KB)
  Saving: 50%
```

---

## 7. Stage 2 — Transformations

**File:** `src/transformations.py`

Three transformations run in order. The sequence matters such that each step depends on the previous one producing output in a specific state.

### Transformation 1: Normalize

Normalization scales every feature column so all values fall between 0.0 and 1.0. Here's the formula:

```
normalized = (value - column_min) / (column_max - column_min)
```

Why is this necessary? Take an IoT sensor reading with five columns: temperature (0–100), humidity (0–100), pressure (around 1013), vibration (near 0), and voltage (0–5). Without normalization, the model treats pressure as roughly 1,000 times more important than voltage just because its numbers are larger. That's not a real signal but it's an accident of measurement units. Normalization removes that bias.

Normalization must happen before quantization. Quantization maps `[0.0, 1.0]` to `[0, 127]`. If values aren't in that range first, the multiplication overflows `int8` and corrupts the data silently.

There's one edge case to handle: a column where every value is identical has a range of zero. Dividing by zero produces `NaN`, which would silently break everything downstream. The code catches this:

```python
col_range = col_max - col_min
output[:] = (array - col_min) / np.where(col_range == 0, 1.0, col_range)
output[:, col_range == 0] = 0.0
```

`np.where(condition, x, y)` picks `x` where the condition is true and `y` elsewhere, applied to every element at once. Zero-range columns get a temporary denominator of `1.0`, then their output gets overwritten with `0.0`.

**Memory change at this step:** none. The dtype stays `float32`, the shape stays the same. Only the values change.

---

### Transformation 2: Reshape

Reshape reorganises the array into the shape the model's input layer expects. It doesn't copy or modify any values.

Why do models need specific shapes? A neural network's input layer is defined at design time with fixed dimensions. A model processing time-series data might require `(windows, timesteps, features)`. The IoT sensor array has shape `(500, 5)`. The target is `(100, 5, 5)` = 100 windows, 5 timesteps each, 5 features. Both have 2,500 total elements.

NumPy stores array data as a flat sequence of bytes in memory. Shape is just metadata whch is a description of how to read those bytes. Reshape changes the metadata without touching the bytes. The result is called a view of the original:

```python
# These two arrays share the same memory block:
original = np.arange(2500, dtype=np.float32).reshape(500, 5)
reshaped = original.reshape(100, 5, 5)

# Modifying one modifies the other:
reshaped[0, 0, 0] = 999
print(original[0, 0])  # prints 999
```

**Memory change at this step:** zero. Same bytes, same dtype, same total elements.

---

### Transformation 3: Quantize

Quantization converts the `float32` array to `int8` by scaling values from `[0.0, 1.0]` to the integer range `[0, 127]`.

| Data Type | Bytes Per Element | Range |
|---|---|---|
| `float32` | 4 | approximately ±3.4 × 10³⁸ |
| `int8` | 1 | -128 to 127 |

The conversion:

```python
SCALE_FACTOR = 127
output = np.round(array * SCALE_FACTOR).astype(np.int8)
```

Worked example:

```
Input (float32):  [0.0,    0.234,  0.5,    0.798,  1.0  ]
× 127:            [0.0,   29.718, 63.5,  101.346, 127.0 ]
np.round():       [0.0,   30.0,   64.0,  101.0,   127.0 ]
.astype(int8):    [0,     30,     64,    101,      127   ]
```

The precision loss is bounded and each value rounds to the nearest integer out of 128 possible values. The maximum error per value is `0.5 / 127`, which is about 0.004. That's predictable and small enough for most AI inference tasks.

Why `int8` specifically? Modern edge AI hardware — Google Coral, ARM Cortex-M chips, ESP32-S3  has dedicated integer arithmetic units. These run `int8` operations faster than `float32` operations. Quantization saves memory and speeds up inference at the same time.

**Memory change at this step:** 75% reduction.

```
embedded_vision_system:
  Before:  float32  shape=(200, 8, 8)  50.00 KB
  After:   int8     shape=(200, 8, 8)  12.50 KB
  Saved: 37,500 bytes
```

### Full Pipeline Memory Summary

| Device | Raw KB | Final KB | Reduction | Final Shape |
|---|---|---|---|---|
| `iot_temperature_sensor` | 9.77 | 2.44 | 75.0% | `(100, 5, 5)` |
| `mobile_phone_accelerometer` | 23.44 | 5.86 | 75.0% | `(200, 5, 6)` |
| `wearable_health_monitor` | 5.86 | 1.46 | 75.0% | `(60, 5, 5)` |
| `embedded_vision_system` | 50.00 | 12.50 | 75.0% | `(200, 8, 8)` |
| `autonomous_vehicle_lidar` | 39.06 | 9.77 | 75.0% | `(400, 5, 5)` |

---

## 8. Stage 3 — Memory Analysis

**File:** `src/memory_analysis.py`

This stage takes the transformation results which already contain before/after memory snapshots at each step and builds a stage-by-stage ledger. It then checks the final array size against real hardware RAM budgets.

### The Stage Ledger

For each device, the ledger records every memory transition from start to finish:

```
Stage 1: float64 -> float32
  Before: 20,000 bytes  dtype=float64
  After:  10,000 bytes  dtype=float32
  Delta:  -10,000 bytes  (-50.0%)
  Why: Each element reduced from 8 bytes to 4 bytes.

Stage 2: normalize
  Before: 10,000 bytes  dtype=float32
  After:  10,000 bytes  dtype=float32
  Delta:  0 bytes  (0.0%)
  Why: Values change, dtype and shape do not.

Stage 3: reshape
  Before: 10,000 bytes  shape=(500, 5)
  After:  10,000 bytes  shape=(100, 5, 5)
  Delta:  0 bytes  (0.0%)
  Why: Returns a view, no data is copied.

Stage 4: quantize
  Before: 10,000 bytes  dtype=float32
  After:   2,500 bytes  dtype=int8
  Delta:  -7,500 bytes  (-75.0%)
  Why: Each element reduced from 4 bytes to 1 byte.
```

Two things stand out from this ledger. Normalization has zero memory cost becuase it just changes values, not structure. Reshape also has zero memory cost. This changes metadata, not data. All memory savings in this pipeline come from two dtype changes: `float64` to `float32`, and `float32` to `int8`.

### RAM Fitness Check

The final `int8` array gets checked against real hardware RAM budgets:

| Hardware Device | RAM | Category |
|---|---|---|
| Arduino Uno (ATmega328P) | 2 KB | Microcontroller |
| STM32F4 (Cortex-M4) | 192 KB | Embedded AI |
| Raspberry Pi Pico | 264 KB | Embedded |
| ESP32 microcontroller | 520 KB | IoT module |
| Google Coral Edge TPU | 8 MB | Edge AI accelerator |
| Raspberry Pi Zero 2W | 512 MB | Single-board computer |
| Mobile phone (low-end) | 512 MB | Consumer device |

The Arduino result is always `DOES NOT FIT`. This is intentional. It shows that even after cutting memory by 75%, some hardware is too constrained for these array sizes without more aggressive compression.

---

## 9. Stage 4 — Validation

**File:** `src/validation.py`

A pipeline that runs without crashing is not the same as a pipeline that produces correct results. Every transformation makes a specific mathematical promise. Validation checks every promise explicitly before the data reaches the model.

In real deployments, a silent data error specifically values slightly out of range, a shape mismatch, an `int8` overflow causes a model to produce wrong predictions without raising any error. The model runs, returns a number, and no one knows the number is wrong. Validation prevents this.

### What Gets Checked

**Raw data checks (Stage 1 output):**

- Array is 2-dimensional
- dtype is `float32` or `float64`
- Shape matches the device configuration
- No `NaN` values — these come from operations like `0.0 / 0.0`
- No `Inf` values — these come from overflow or division by zero

**After `normalize()`:**

- dtype is still `float32`
- Shape is identical to the input
- Every value is within `[0.0, 1.0]`, with a tolerance of `0.000001` for floating point rounding
- No `NaN` or `Inf` introduced

**After `reshape()`:**

- Shape matches the requested target exactly
- Total element count is identical to before reshape
- dtype is unchanged
- Total bytes are identical — confirming a view was returned, not a copy

**After `quantize()`:**

- dtype is `int8`
- All values are in `[0, 127]`
- No value is `-128` — this signals an `int8` overflow
- Memory is exactly one quarter of the pre-quantize array

### Why `-128` Signals a Bug

`int8` stores values from `-128` to `127`. If a computation produces a value above `127`, `int8` wraps it around into the negative range, starting at `-128`. A `-128` in an array that should only contain `[0, 127]` means the input to quantization was not in `[0.0, 1.0]` so normalization either failed or was skipped.

### The Verdict Rule

```python
verdict = "PASSED" if failed_checks == 0 else "FAILED"
```

One failed check anywhere causes the whole device to get a `FAILED` verdict. There's no partial pass. If the data doesn't meet every guarantee, it's not safe to send to the model.

---

## 10. NumPy Concepts Used in This Project

Every NumPy feature in this project is used for a specific reason. Here's what each one does and why it appears.

### Array Initialisation Methods

| Method | Use It When | Memory Cost |
|---|---|---|
| `np.empty()` | Every element will be overwritten before any is read | Allocation only — no write pass |
| `np.zeros()` | Zero is a meaningful starting value (padding, accumulation) | Allocation + full write pass |
| `np.ones()` | One is a meaningful starting value (multiplicative masks) | Allocation + full write pass |
| `np.full()` | A specific non-zero constant is needed (sentinel values) | Allocation + full write pass |
| `np.eye()` | An identity matrix is needed (transforms, covariance) | Allocation + selective write |
| `np.arange()` | A sequential index or evenly spaced values are needed | Allocation + arithmetic |

`np.empty()` appears in `normalize()` because every element in the output array gets overwritten by the normalization formula before anything reads it. Writing zeros there first would be thrown away immediately making pointless extra work.

### Broadcasting

```python
output[:] = (array - col_min) / np.where(col_range == 0, 1.0, col_range)
```

`col_min` has shape `(n_features,)`. `array` has shape `(n_samples, n_features)`. NumPy subtracts each column's minimum from every row of that column simultaneously, in this no Python loop needed. This is broadcasting: NumPy expands the smaller array along the missing dimension to match the larger one.

### Views vs Copies

```python
# reshape returns a view -- no new memory
reshaped = array.reshape(100, 5, 5)

# astype returns a copy -- new memory allocated
float32_array = float64_array.astype(np.float32)
```

A view shares memory with the original array. Changing one changes the other. A copy allocates new memory and the two arrays are fully independent. Knowing the difference matters when you're tracking memory on a device with a tight budget.

### dtype-Aware Memory Calculation

```python
total_bytes = array.size * array.itemsize
# same result:
total_bytes = array.nbytes
```

`array.size` is the total element count. `array.itemsize` is bytes per element. Multiply them and you get the exact bytes that array occupies in RAM. This calculation is behind every memory check in the pipeline.

### `np.clip()`

```python
np.clip(output, 0.0, 1.0, out=output)
```

Forces every element into `[0.0, 1.0]`. Values below `0.0` become `0.0`. Values above `1.0` become `1.0`. The `out=output` parameter writes the result back into the same array with no new allocation. This fixes floating point rounding errors that can push a normalized value to `1.0000001` or `-0.0000001`.

### `np.where()`

```python
np.where(col_range == 0, 1.0, col_range)
```

Element-wise conditional. Where `col_range` equals zero, use `1.0`. Everywhere else, use the original `col_range` value. This prevents division by zero in constant columns, without breaking broadcasting by using a Python `if` statement.

### `np.round()`

```python
output = np.round(array * SCALE_FACTOR).astype(np.int8)
```

Rounds each element to the nearest integer before the `int8` conversion. Without rounding, `63.9` becomes `63` instead of `64` — truncation rather than rounding. Using `np.round()` keeps the maximum error at `0.5 / 127`, which is about 0.004 per value.

---

## 11. Real Hardware RAM Budgets

The memory analysis stage checks every pipeline output against these actual RAM specifications. These are real numbers from real devices.

| Device | RAM | Notes |
|---|---|---|
| Arduino Uno (ATmega328P) | 2 KB | No pipeline array fits here — shows extreme constraint |
| STM32F4 (Cortex-M4) | 192 KB | Common in embedded AI work |
| Raspberry Pi Pico | 264 KB | Popular low-cost embedded board |
| ESP32 microcontroller | 520 KB | One of the most widely used IoT chips |
| Google Coral Edge TPU | 8 MB | Purpose-built for edge AI inference |
| Raspberry Pi Zero 2W | 512 MB | Entry-level single-board computer |
| Mobile phone (low-end) | 512 MB | Minimum RAM on a basic smartphone |

The Arduino is always `DOES NOT FIT` and that's the point. It shows that 75% memory reduction is not enough for every device. Some hardware needs more aggressive compression before any inference is possible.

---

## 12. Installation and Usage

### Requirements

- Python 3.10 or higher — the `int | None` syntax requires 3.10+
- NumPy

### Install

```bash
pip install numpy
```

### Run the Full Pipeline

```bash
python main.py
```

### Run Individual Stages

```bash
python src/data_generation.py
python src/transformations.py
python src/memory_analysis.py
python src/validation.py
```

### Run With a Fixed Seed

To get the same data every run, change the last line of `main.py`:

```python
sys.exit(main(seed=42))
```

---

## 13. Running the Tests

The test suite uses Python's built-in `unittest` framework. Nothing extra to install.

```bash
# Verbose output showing each test by name:
python -m pytest tests/test_pipeline.py -v

# Using Python's built-in runner:
python tests/test_pipeline.py
```

### Test Coverage

| Test Class | What It Tests | Number of Tests |
|---|---|---|
| `TestDataGeneration` | `data_generation.py` | 9 |
| `TestNormalize` | `normalize()` | 8 |
| `TestReshape` | `reshape()` | 8 |
| `TestQuantize` | `quantize()` | 9 |
| `TestMemoryAnalysis` | `memory_analysis.py` | 7 |
| `TestValidation` | `validation.py` | 11 |
| `TestFullPipelineIntegration` | All modules connected | 5 |
| **Total** | | **57** |

### Test Strategy

**Unit tests** build input manually with known values, so the expected output can be calculated before the function runs. The test then checks whether the actual output matches.

**Integration tests** run the complete pipeline for all five devices and check that the final validation verdict is `PASSED` for every one. This is the most important test since it confirms all four modules work correctly when connected.

**Deliberate failure tests** pass broken input on purpose corresponding  to wrong dtype, values out of range, `NaN` injected and verify that the validators catch each specific problem.

---

## 14. What You Learn From This Project

After working through this project, here's what you'll understand clearly:

- **Memory arithmetic** — How to calculate the exact bytes an array uses (`size × itemsize`) and how dtype choice controls that number directly.

- **Why dtype selection is an engineering decision** — `float64` vs `float32` vs `int8` is not a style preference. It's about fitting data into a fixed physical memory budget.

- **What broadcasting actually does** — How NumPy applies operations between arrays of different shapes without loops, why it works, and when it breaks.

- **Views vs copies** — When NumPy returns a reference to existing memory versus allocating new memory, and why that matters for correctness.

- **Why transformation order matters** — The mathematical reason normalization must happen before quantization, and what happens if you swap the order.

- **What validation is actually for** — The difference between a pipeline that runs without crashing and one that produces mathematically correct output.

- **How hardware constraints drive code decisions** — Why every choice in this pipeline(dtype, shape, transformation order) traces back to the physical constraints of the hardware the model runs on.

---

## 15. License

MIT License. Take this code, use it, modify it, teach with it, build on it for free, for any purpose.s