# Netra Profiler

[![PyPI version](https://img.shields.io/pypi/v/netra-profiler.svg?color=blue)](https://pypi.org/project/netra-profiler/)
[![Downloads](https://static.pepy.tech/badge/netra-profiler)](https://pepy.tech/project/netra-profiler)
[![CI/CD](https://github.com/netrabase/netra-profiler/actions/workflows/ci.yaml/badge.svg)](https://github.com/netrabase/netra-profiler/actions)

### High-performance data profiling and quality engine built with Polars

Netra Profiler is a high-performance, out-of-core data profiling and quality engine built with [Polars](https://github.com/pola-rs/polars). It computes full-dataset statistical profiles, detects data quality anomalies, compares profiles for schema and statistical drift, and auto-generates **Open Data Contract Standard (ODCS v3.1.0)** YAML contracts ready for enforcement with [Netra Validator](https://github.com/netrabase/netra-validator).

## Why Netra Profiler?

As datasets grow, traditional profiling tools load everything into RAM and crash, fall back to rough samples that miss edge-case anomalies, or spin up cloud clusters just to run routine checks. Netra Profiler builds an out-of-core execution scheduler on top of Polars to get the most out of a single machine by profiling larger-than-memory datasets (e.g., 39.2 GiB Parquet, 24 columns, 500 million rows on a 32 GiB laptop; see [Performance Benchmarks](#performance-benchmarks)) so you can stay local longer, avoid premature cloud or cluster migrations, and keep compute and energy costs predictable.

## Performance Benchmarks

> *Note: All scripts used to generate the synthetic datasets, run the benchmarks, and verify numerical accuracy can be found in the [`benchmarks/`](https://github.com/netrabase/netra-profiler/tree/main/benchmarks) directory.*

### Methodology

To evaluate Netra Profiler under realistic scientific and industrial workloads, we designed a synthetic **LOFAR Radio Telescope Station Telemetry** dataset based on the system architecture and antenna anomaly taxonomy described in [*"Real-time station monitor and stationtest pipelines for LOFAR 2.0, Wang et al. (2025)"*](https://arxiv.org/abs/2503.02425):

- **Schema (24 Profiled Columns):** Models high-volume station receiver unit (RCU) telemetry combining high-cardinality identifiers and corrupted primary keys, 64-bit floating-point sensor streams, categorical state flags, boolean RFI indicators, timestamps, and nested/text fields with injected anomalies (thermal spikes, `NaN` values, zero-inflation, high-null columns, whitespace strings, and string-length spikes).
- **Profiling Workload:** Every benchmark run executes the full profiling and diagnostic pipeline end-to-end using [`lofar_netra_config.yaml`](https://github.com/netrabase/netra-profiler/blob/main/benchmarks/configs/lofar_netra_config.yaml):
  1. **Univariate & Higher-Order Statistics:** Null counts, min/max, mean, standard deviation, zero counts, string length statistics, exact streaming skewness and kurtosis, and Top-K frequent values across all 24 columns.
  2. **Cardinality & Distributions:** 20-bin streaming histograms for all numeric columns, plus exact cardinality and exact quartiles (`p25`, `p50`, `p75`) in Standard mode, or HyperLogLog approximate cardinality in Low-Memory mode.
  3. **Multivariate Correlations & Quality Alerts:** Full pairwise Pearson (78 pairs) and Spearman (78 pairs) correlation matrices via systematic sampling (`~100,000` rows), followed by automated anomaly detection (28 alerts in Standard mode, 20–21 alerts in Low-Memory mode).
- **Measurement Protocol & Units:** Every iteration runs inside an isolated Python subprocess to guarantee clean allocator state and accurate OS-level Peak RAM (`resource.getrusage` / `ru_maxrss`). All file sizes, memory figures, and throughput rates use binary IEC units (`1 GiB = 1024³ bytes`, `1 MiB = 1024² bytes`) to match OS telemetry and Polars' memory reporting 1:1. Scaling benchmarks (`10M–500M` on Laptop, `1B` on EC2) execute **1 warmup pass followed by 3 timed iterations**, reporting the **median** and run-to-run standard deviation (`± std`). Multi-billion-row stress runs (`2B` and `3B` on EC2) execute a **single cold-start pass** (`--skip-warmup --iterations 1`).
- **On-Disk vs. In-Memory Footprint:** Compressed sizes reflect Snappy Parquet files on disk. Because this telemetry schema is dominated by high-entropy 64-bit sensor floats and unique identifiers (which compress less aggressively than repeated categorical strings), files expand by **~1.87x in uncompressed Apache Arrow memory** when materialized (e.g., `235.34 GiB` on disk at 3 billion rows represents **~439.5 GiB** uncompressed).

### A. Single-Node Execution (10 Million to 500 Million Rows)

All local benchmarks were executed on a standard consumer laptop:

- **CPU:** Intel(R) Core(TM) i7-10750H @ 2.60GHz (6 Physical / 12 Logical Cores)
- **RAM:** 31.16 GiB usable (32 GiB Physical)
- **OS:** Ubuntu 24.04.4 LTS (Linux 7.0)
- **Storage:** 512 GB NVMe SSD

| Scale | Compressed Size (In-Memory Size) | Standard Mode (Time / Peak RAM) | Low-Memory Mode (Time / Peak RAM) |
| :--- | :--- | :--- | :--- |
| **10M** | 0.78 GiB (~1.5 GiB) | **7.73s** (±0.04s) / 1.61 GiB | **3.28s** (±0.01s) / **1.69 GiB** |
| **50M** | 3.92 GiB (~7.3 GiB) | **38.80s** (±0.69s) / 3.00 GiB | **16.49s** (±0.28s) / **1.92 GiB** |
| **100M** | 7.84 GiB (~14.6 GiB) | **83.10s (~1.4m)** (±1.56s) / 5.87 GiB | **34.65s** (±0.22s) / **2.13 GiB** |
| **200M** | 15.69 GiB (~29.3 GiB) | **173.43s (~2.9m)** (±5.17s) / 12.98 GiB | **70.98s (~1.2m)** (±0.25s) / **2.10 GiB** |
| **500M** | 39.22 GiB (~73.2 GiB) | **540.29s (~9.0m)** (±8.70s) / **10.83 GiB** | **189.27s (~3.2m)** (±0.56s) / **2.31 GiB** |

**Key Takeaways:**
- **Larger-Than-Memory Profiling on a Laptop:** At 500 million rows, the dataset is `39.22 GiB` even compressed on disk (`~73.2 GiB` uncompressed), more than double the laptop's `31.16 GiB` of usable RAM. Netra Profiler computes a **100% exact profile** in **9.0 minutes** using `10.83 GiB` of RAM, or a **Low-Memory profile** in **3.2 minutes** using just **`2.31 GiB`** of RAM.
- **Bounded Memory via Dynamic Partitioning (`200M` vs. `500M`):** In Standard mode, Peak RAM actually *drops* from **`12.98 GiB` at 200M rows to `10.83 GiB` at 500M rows** despite 2.5x more data. Once high-cardinality columns exceed the host's memory budget, Netra Profiler automatically hash-partitions exact unique counts into smaller streaming batches to prevent OOM crashes.
- **Minimal Memory Growth in Low-Memory Mode:** Scaling the dataset **50x** (from 10M to 500M rows) increases Low-Memory Peak RAM by only **`0.62 GiB`** (`1.69 GiB` to `2.31 GiB`), while running **2.85x faster** and using **78.7% less RAM** than Standard mode at 500M rows.

### B. Cloud Scale-Up (1 Billion to 3 Billion Rows)

In LOFAR 2.0, each station's Local Control Unit (LCU) is equipped with a **16-core / 32-thread processor and 64 GiB of RAM** ([Wang et al., 2025, Sec. 5](https://arxiv.org/abs/2503.02425)). To evaluate Netra Profiler on an equivalent hardware profile, we benchmarked 1-billion to 3-billion-row workloads on a matching AWS EC2 compute node:

- **Instance:** AWS EC2 `c8id.8xlarge`
- **CPU:** Intel(R) Xeon(R) 6975P-C (16 Physical / 32 Logical vCPUs)
- **RAM:** 61.77 GiB usable (64 GiB Instance Class)
- **OS:** Ubuntu 24.04.1 LTS (Linux 7.0 AWS)
- **Storage:** Attached Nitro NVMe SSD

| Scale | Compressed Size (In-Memory Size) | Standard Mode (Time / Peak RAM) | Low-Memory Mode (Time / Peak RAM) |
| :--- | :--- | :--- | :--- |
| **1B**<sup>†</sup> | 78.45 GiB (~146.5 GiB) | **209.44s (~3.5m)** (±3.68s) / 31.72 GiB | **67.33s (~1.1m)** (±0.13s) / **5.82 GiB** |
| **2B**<sup>‡</sup> | 156.89 GiB (~293.0 GiB) | **558.43s (~9.3m)** / 38.01 GiB | **152.77s (~2.5m)** / **5.70 GiB** |
| **3B**<sup>‡</sup> | 235.34 GiB (~439.5 GiB) | **1,010.83s (~16.8m)** / 56.48 GiB | **246.59s (~4.1m)** / **5.81 GiB** |

<sup>†</sup> *Median of 3 timed iterations following 1 warmup pass.*
<sup>‡</sup> *Single cold-start pass (`--skip-warmup --iterations 1`).*

**Key Takeaways:**
- **~439.5 GiB Uncompressed Data in 56.48 GiB RAM:** Standard mode computes a 100% exact profile of **3 billion rows** (`235.34 GiB` Parquet / `~439.5 GiB` uncompressed), including exact unique counts across every column, exact quartiles, histograms, and 156 correlation pairs, in **16.8 minutes**, processing nearly 8x its peak memory footprint on a single 64 GiB node.
- **Steady RAM Usage Across 1B to 3B Rows in Low-Memory Mode:** Tripling the workload from `78.45 GiB` (1B) to `235.34 GiB` (3B) keeps Low-Memory Peak RAM steady (`5.82 GiB` ➔ `5.70 GiB` ➔ `5.81 GiB`). At 3 billion rows, Low-Memory mode finishes in **4.1 minutes**, **4.1x faster** and using **9.7x less RAM (-89.7%)** than Standard mode.
- **Expected Scaling Trade-Off in Standard Mode:** As high-cardinality columns grow from 1B to 3B rows, Netra Profiler increases the number of hash-partitioning waves to keep Peak RAM inside host memory, causing Standard runtime to grow slightly faster than linear (`209.44s` ➔ `558.43s` ➔ `1,010.83s`), while Low-Memory mode stays near-linear and disk-bound.

### C. Throughput & Execution Stability

#### 1. Standard Mode

| Environment | Scale Range | Row Velocity | Disk Throughput | Run-to-Run Std Dev (`± std`) |
| :--- | :--- | :--- | :--- | :--- |
| **Laptop (32 GiB)** | 10M - 500M | **0.93M - 1.29M rows/s** | 74.3 - 104.0 MiB/s | ±0.04s (10M) to ±8.70s (500M) |
| **EC2 `c8id.8xlarge` (64 GiB)** | 1B - 3B | **2.97M - 4.77M rows/s** | **238.4 - 383.5 MiB/s** | **±3.68s** (1B) |

#### 2. Low-Memory Mode

| Environment | Scale Range | Row Velocity | Disk Throughput | Run-to-Run Std Dev (`± std`) |
| :--- | :--- | :--- | :--- | :--- |
| **Laptop (32 GiB)** | 10M - 500M | **2.64M - 3.05M rows/s** | 212.2 - 244.7 MiB/s | ±0.01s (10M) to ±0.56s (500M) |
| **EC2 `c8id.8xlarge` (64 GiB)** | 1B - 3B | **12.17M - 14.85M rows/s** | **977.3 - 1,193.1 MiB/s** | **±0.13s** (1B) |

**Key Takeaways:**
- **Sustained ~1 GiB/s Throughput at Multi-Billion Scale:** On the 32-vCPU EC2 instance, Low-Memory mode profiles 1 billion rows at **`1,193.1 MiB/s` (`14.85M rows/s`)** and sustains **`977.3 MiB/s` (`12.17M rows/s`)** even on a cold-start `235.34 GiB` (3B-row) scan.
- **Predictable Memory-vs-Time Trade-Off in Standard Mode:** Standard throughput tapers gradually at multi-billion scale (`4.77M` ➔ `2.97M rows/s` from 1B to 3B) as additional hash-partitioning passes trade extra I/O scans to keep peak RAM inside the 64 GiB node limit.
- **Tight Execution Stability:** Multi-iteration variance stays under **3.0% CV** across all Standard runs (**1.8% CV** at 1B: `±3.68s` on `209.44s`) and under **1.7% CV** across all Low-Memory runs, tightening to **0.2%-0.3% CV** at scale (`±0.56s` on `189.27s` at 500M; `±0.13s` on `67.33s` at 1B).

## Features

- **Out-of-Core Execution Engine:** Uses cost-based batch scheduling, hash-partitioned exact unique counts, and histogram-narrowed exact quantiles to compute full-dataset statistics beyond physical RAM without materializing entire columns into memory or global sorts.
- **Comprehensive Statistical Profiling:** Computes summary statistics, exact unique counts, exact quantiles (`p25`, `p50`, `p75`), skewness, kurtosis, histograms, Top-K values, and pairwise Pearson and Spearman correlations (see [Supported Metrics & Roadmap](#supported-metrics--roadmap)).
- **Low-Memory Mode (`--low-memory`):** Keeps RAM usage nearly flat at scale by replacing exact unique counts with HyperLogLog estimates and skipping quantiles, IQR outlier alerts, and exact duplicate-key checks, while retaining all other metrics, including exact skewness, kurtosis, histograms, Top-K values, and correlations.
- **Configurable Quality Diagnostics:** Evaluates profiles against global and per-column YAML rules to flag missing or whitespace-only data, constant columns, zero-inflation, skewness, Tukey IQR outliers, high cardinality, string-length anomalies, excessive duplicates, corrupted primary keys, numeric-looking strings, and collinear features.
- **CI/CD Quality Gates:** Enforces automated pipeline checks with strict exit codes (`--fail-on-critical`, `--fail-on-warnings`) for GitHub Actions, GitLab CI, Airflow, and Dagster.
- **Schema & Statistical Diffing:** Compares two JSON profiles in milliseconds to detect schema mutations, type changes, volume shifts, and statistical drift.
- **ODCS v3.1.0 Contract Generation:** Translates computed profiles and configuration thresholds into [Open Data Contract Standard (v3.1.0)](https://bitol-io.github.io/open-data-contract-standard/v3.1.0/) YAML contracts ready for enforcement with [Netra Validator](https://github.com/netrabase/netra-validator).
- **Complex Type Support:** Automatically flattens nested JSON/Parquet Structs and computes length statistics for Lists and Arrays.
- **Strictly Typed Output & Dual Interface:** Emits a strictly typed JSON payload (`--json`) or Python dictionary (`NetraProfile`) alongside an interactive terminal UI and typed Python API.

### Supported Metrics & Roadmap

| Metric Category | Feature | Target Data Types | Status |
| :--- | :--- | :--- | :--- |
| **Universal** | Null Count | All Types | ✅ Active |
| | Exact Cardinality (`n_unique`) | All Types (Standard) | ✅ Active |
| | Approximate Cardinality (HyperLogLog) | All Types (`--low-memory`) | ✅ Active |
| **Numeric** | Min, Max, Mean | Integers, Floats | ✅ Active |
| | Standard Deviation | Integers, Floats | ✅ Active |
| | Skewness & Kurtosis | Integers, Floats | ✅ Active |
| | Exact Quantiles (p25, p50, p75) | Integers, Floats (Standard) | ✅ Active |
| | Zero Count Detection | Integers, Floats | ✅ Active |
| | Streaming Histograms | Integers, Floats | ✅ Active |
| **Categorical / Text** | Min / Max (Lexicographical) | Strings, Categoricals, Enums | ✅ Active |
| | String Lengths (Min, Max, Mean) | Strings, Categoricals, Enums | ✅ Active |
| | Top-K Frequent Values | Strings, Categoricals, Enums | ✅ Active |
| | Regex / Pattern Matching | Strings | 🔮 Future |
| **Temporal** | Min, Max, Span | Datetime, Date | ✅ Active |
| | Distribution by Time/Day | Datetime, Date | 🔮 Future |
| **Multivariate** | Pearson Correlation Matrix | Integers, Floats | ✅ Active |
| | Spearman Rank Correlation | Integers, Floats | ✅ Active |
| | Cramer's V (Categorical) | Strings, Categoricals | 🔮 Future |
| **Complex Types** | Automatic Struct Flattening | Structs | ✅ Active |
| | Array / List Length Distributions | Lists, Arrays | ✅ Active |

## Installation

We recommend installing Netra Profiler with [uv](https://github.com/astral-sh/uv):

```bash
uv pip install netra-profiler
```

Or with standard `pip`:

```bash
pip install netra-profiler
```

## Quickstart

### 1. Command Line

Profile CSV, Parquet, JSON, and Arrow/IPC files directly from the terminal:

```bash
netra profile path/to/your/dataset.csv
```

![Netra Profiler CLI](https://raw.githubusercontent.com/netrabase/netra-profiler/refs/heads/main/docs/assets/cli_showcase.png)

#### CLI Options & Quality Gates

- `--low-memory`: Runs in Low-Memory mode (HyperLogLog cardinality; skips quantiles, IQR outlier alerts, and exact duplicate-key checks).
- `--config <path>`: Path to a custom `netra_config.yaml` file.
- `--fail-on-critical`: Enables the CI/CD quality gate and exits with code `1` if any `CRITICAL` anomalies are detected.
- `--fail-on-warnings`: Enables the strictest CI/CD quality gate and exits with code `1` if any `WARNING` or `CRITICAL` anomalies are detected.
- `-i, --ignore <column>`: Excludes specific columns from profiling (e.g., raw hashes, free-text blobs, or PII).
- `--full-inference`: Forces full file scan for schema inference. Useful for CSVs where column types change deep into the file.
- `--json`: Disables the terminal UI and prints the strictly typed profile payload as JSON to `stdout`.

### 2. Python API

Netra Profiler accepts eager or lazy Polars DataFrames (`pl.DataFrame` / `pl.LazyFrame`) and returns a strictly typed `NetraProfile` dictionary for programmatic quality gates and downstream metadata workflows:

```python
import polars as pl
from netra_profiler import Profiler

# 1. Load your data using Polars
df = pl.scan_parquet("sales_data.parquet")

# 2. Initialize the Profiler
profiler = Profiler(
    df=df,
    dataset_name="Q3_Sales",
    low_memory=False,
    ignore_columns=["transaction_id", "customer_hash"], # Skip high-cardinality IDs to save RAM
)

# 3. Run the profiler
profile = profiler.run(bins=20, top_k=10)

# 4. Access the strictly typed metrics
print(f"Total Rows Profiled: {profile['dataset']['row_count']:,}")

if "revenue" in profile["columns"]:
    mean_revenue = profile["columns"]["revenue"].get("mean")
    print(f"Revenue Mean: ${mean_revenue:.2f}")

# 5. Inspect diagnostic alerts (CRITICAL, WARNING, INFO) and fail downstream logic as needed
alerts = profile.get("alerts", [])
critical_issues = [a for a in alerts if a["level"] == "CRITICAL"]

if critical_issues:
    print(f"\n[PIPELINE HALTED] Found {len(critical_issues)} critical data issues!")
    for issue in critical_issues:
        print(f" - [{issue['column_name']}] {issue['type']}: {issue['message']}")
    raise ValueError("Data quality checks failed. Upstream data contract violated.")
```

### 3. Data Drift & Schema Diffing

Compare two generated profiles to detect added/dropped columns, data type mutations, row-count shifts, and statistical drift. Because `netra diff` operates strictly on the JSON profiles rather than rescanning the raw datasets, it runs in `O(1)` time regardless of dataset size.

**1. Generate the baseline and target profiles:**

```bash
netra profile yesterday.parquet --json > baseline.json
netra profile today.parquet --json > target.json
```

**2. Run the diff check:**

```bash
netra diff baseline.json target.json
```

*(Pass `--fail-on-critical` or `--fail-on-warnings` to fail CI/CD builds on breaking schema changes or threshold violations.)*

**Python API:**

```python
import json
from netra_profiler.diff import DiffEngine

# 1. Load the generated profiles
with open("baseline.json", "r") as f:
    reference_profile = json.load(f)
with open("target.json", "r") as f:
    target_profile = json.load(f)

# 2. Run the diff operation (optional: pass config=...)
engine = DiffEngine(reference_profile, target_profile)
report = engine.run()

# 3. Handle Drift Alerts
drift_alerts = report.get("alerts", [])
for alert in drift_alerts:
    print(f"[{alert['level']}] {alert['column_name']} ({alert['diff_type']}): {alert['message']}")
```

### 4. Universal Configuration (`netra_config.yaml`)

Netra uses a centralized `netra_config.yaml` file to manage CI/CD quality gates, diagnostic thresholds, and drift rules across the Netra suite. Rules cascade from `global_thresholds` to per-column `column_overrides`, and any check can be disabled explicitly by setting its threshold to `false`:

```yaml
# ---------------------------------------------------------
# PIPELINE: CI/CD Execution State
# ---------------------------------------------------------
pipeline:
  fail_on_critical: true         # Halt the process (exit 1) if CRITICAL alerts are found
  fail_on_warnings: false        # Halt the process if WARNING alerts are found

# ---------------------------------------------------------
# DIAGNOSTICS: Dataset Quality Rules
# ---------------------------------------------------------
diagnostics:
  # GLOBAL THRESHOLDS: Apply to all columns by default
  global_thresholds:
    # Null & Missing Data
    null_critical_threshold: 0.95           # Alert CRITICAL if > 95% null (Near-Empty Column)
    null_warning_threshold: 0.50            # Alert WARNING if > 50% null (High Nulls)
    blank_warning_threshold: 0.10           # Alert WARNING if > 5% whitespace-only strings
    
    # Variance & Entropy
    constant_check_enabled: true            # Alert CRITICAL if column has only 1 unique value
    zero_inflated_threshold: 0.10           # Alert WARNING if > 10% of numeric values are zero
    
    # Statistical Distribution
    skew_threshold: 2.0                     # Alert WARNING if absolute skewness exceeds 2.0
    outlier_iqr_multiplier: 3.0             # Alert WARNING for extreme outliers (Tukey IQR method)
    
    # Strings & Categoricals
    high_cardinality_threshold: 10000       # Alert WARNING if unique strings > 10,000
    string_length_anomaly_multiplier: 50.0  # Alert WARNING if max/min string length deviates from mean
    
    # Identifiers & Primary Keys
    id_uniqueness_threshold: 0.99           # Alert INFO if > 99% unique (Likely Primary Key)
    min_rows_for_pk_check: 100              # Skip ID checks for tables smaller than 100 rows
    max_duplicate_percent: 0.90             # Alert WARNING if duplicate ratio exceeds 90%
    
    # Schema & Correlation
    possible_numeric_sample_size: 5         # Top-K sample size to detect Strings acting as Numbers
    high_correlation_threshold: 0.95        # Alert WARNING if two numeric columns are > 95% correlated

  # COLUMN OVERRIDES: Surgical exceptions to global rules
  column_overrides:
    # Example: 'middle_name' is expected to be mostly empty
    middle_name:
      null_critical_threshold: false        # Disable critical null check completely
      null_warning_threshold: 0.99          # Only warn if it's 99% empty
      
    # Example: 'is_active' is a heavily imbalanced boolean flag
    is_active:
      constant_check_enabled: false         # Prevent alerts if all users happen to be active
      zero_inflated_threshold: false        # Prevent alerts if most values are 0 (False)
      
    # Example: 'customer_hash' is naturally highly cardinal
    customer_hash:
      high_cardinality_threshold: false     # Disable cardinality warning for this specific ID

# ---------------------------------------------------------
# DIFF: Data Drift & Schema Comparison Rules
# ---------------------------------------------------------
diff:
  global_thresholds:
    schema_change_level: "CRITICAL"         # Alert CRITICAL if columns are added/dropped
    type_change_level: "CRITICAL"           # Alert CRITICAL if data types mutate
    row_count_shift_pct: 0.20               # Alert WARNING if total rows change by > 20%
    mean_shift_pct: 0.10                    # Alert WARNING if the mean shifts by > 10%
    null_count_shift_pct: 0.10              # Alert WARNING if missingness shifts by > 10%

  column_overrides:
    daily_revenue:
      mean_shift_pct: 0.50                  # Revenue fluctuates; relax the shift threshold
    user_id:
      n_unique_shift_pct: false             # Disable cardinality shift alerts for IDs
```

Netra Profiler automatically loads `netra_config.yaml` from the current working directory. You can also supply a configuration explicitly:

#### Command Line Flag

```bash
netra profile dataset.parquet --config path/to/custom_config.yaml
```

#### Environment Variable

```bash
export NETRA_CONFIG="/etc/netra/production_rules.yaml"
netra profile dataset.parquet
```

#### Python API

```python
import yaml
from netra_profiler import Profiler

# Option A: Load from a YAML file
with open("rules.yaml", "r") as f:
    config = yaml.safe_load(f)

# Option B: Pass a dictionary directly
config = {
    "diagnostics": {
        "global_thresholds": {"null_critical_threshold": 0.80},
        "column_overrides": {"status": {"constant_check_enabled": False}}
    }
}

profiler = Profiler(df, config=config)
```

### 5. Data Contract Generation (ODCS v3.1.0)

`netra contract` translates a computed JSON profile and optional `netra_config.yaml` thresholds into an **Open Data Contract Standard (v3.1.0)** YAML contract ready for enforcement with [Netra Validator](https://github.com/netrabase/netra-validator):

**1. Generate the JSON Profile:**

```bash
netra profile dataset.parquet --json > profile.json
```

**2. Generate the Contract:**

```bash
netra contract profile.json --config netra_config.yaml > contract.yaml
```

**3. Enforce the contract against incoming datasets with Netra Validator:**

```bash
netra validate incoming_batch.parquet contract.yaml
```

**What the Generator Handles Automatically:**

- **Schema Mapping:** Translates Polars native types (`Int*`, `Float*`/`Decimal*`, `Date*`/`Time*`, `Boolean`, strings) into ODCS `physicalType` and `logicalType` definitions.
- **Empirical Bounds:** Populates `logicalTypeOptions` directly from observed profile statistics: `minimum` and `maximum` for numeric columns, and `minLength` and `maxLength` for strings.
- **Completeness:** Marks zero-null columns as `required: true`. For nullable columns, translates `null_critical_threshold` and `max_duplicate_percent` config rules into nested `quality` rules (`nullValues`, `duplicateValues`).
- **Candidate Rule Hints:** Leaves contextual, commented-out rule blocks for human review and one-line enforcement, including:
  - Dataset-level `rowCount` bounds
  - `primaryKey: true` candidates for zero-null, high-uniqueness columns
  - Low-cardinality `invalidValues` / `validValues` allowlists (2–5 distinct clean string values) and single-value regex `pattern` hints
  - SQL `COUNT(DISTINCT)` cardinality bounds for higher-cardinality string columns
  - Temporal `minimum` / `maximum` bounds for date and timestamp columns
