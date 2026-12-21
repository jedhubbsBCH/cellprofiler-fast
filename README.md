# cellprofiler-cuda (`cp4-cuda`)

Drop-in **CUDA + C99 + in-RAM HDF5** accelerator for **CellProfiler 4.2.8**¹ that executes **unmodified `.cppipe` pipelines** inside the official `cellprofiler/cellprofiler:4.2.8` container with verified numerical parity across all ~4,650 image and single-cell output columns.

Supports consumer **NVIDIA GeForce RTX 20/30/40/50-series** (`RTX 2060` through `RTX 5090`), workstation/data-center GPUs (`T4`, `A100`, `L40S`, `RTX 6000 Ada`, `H100`, `B200`, `RTX PRO 6000 Blackwell`), and a zero-GPU **`--gpu cpu` pure-C99 mode** (~3–4× faster than multi-container stock CellProfiler on Linux, macOS, and Windows WSL2).

---

## Why `cellprofiler-cuda`?

Existing post-segmentation libraries such as `cp_measure` re-implement selected measurement functions as a Python/Numba API, which requires rewriting pipelines outside CellProfiler and leaves illumination correction, image enhancement, object segmentation, and `.cppipe` serialization unaccelerated.

`cellprofiler-cuda` accelerates the **entire `.cppipe` execution graph in place**:

| Capability | Stock `cellprofiler:4.2.8` | `cp_measure` (Python/Numba) | `cellprofiler-cuda` (`cp4-cuda`) |
|---|---|---|---|
| Runs unmodified `.cppipe` + `LoadData.csv` | Yes | No (Python API only) | **Yes (drop-in)** |
| `CorrectIlluminationCalculate` / `Apply` | Slow single-process | Not included | **Multi-core `/dev/shm` map-reduce + CUDA (`17.6×`, `0.0`-ULP exact)** |
| `IdentifyPrimary/Secondary/TertiaryObjects` | Python / SciPy / Centrosome | Not included | **C99 + CUDA 2D FH-EDT, `0`-ULP bucket `threshold_li`, min-heap geodesic Dijkstra** |
| `MeasureGranularity` / `Colocalization` / `Texture` / `Zernike` / `RadialDistribution` | Single-core Python/Cython | CPU Numba subset | **10 multi-stream CUDA kernels + 0-ULP C99 fallbacks** |
| Per-FOV `Measurements` backing store | Disk-backed `HDF5Dict` (`h5py` + `os.fsync`) | N/A | **In-RAM `FastMemoryHDF5Dict` (zero temp HDF5 I/O)** |
| Container & JVM lifecycle | Cold JVM + Python start per shard | N/A | **Single persistent fork-COW worker pool + dynamic work-stealing + C99 direct CSV streamer** |
| Non-JUMP / 3D / masked-image `.cppipe` modules | Native | Unsupported | **Automatic per-module fallback to stock CellProfiler 4.2.8** |

---

## Measured Benchmarks & Numerical Parity

All benchmarks were measured on an `Intel Xeon w7-2495X` (`24` physical cores / `48` threads, `503 GB` RAM) comparing unpatched `cellprofiler/cellprofiler:4.2.8` (48 concurrent container shards) against `cp4-cuda` across pure-CPU (`--gpu cpu`), Ada (`sm_89`), and Blackwell (`sm_120`). Raw JSON telemetry and parity receipts are archived in [`benchmarks/results/`](benchmarks/results/).

### 1. Full 1,110-FOV 5-Channel Plate (`1080×1080` uint16, `36,001` Segmented Cells)

| Backend | Hardware | Analysis Wall Time | Throughput | Speedup vs 48-Shard Stock | Feature Failures (`>1e-4` abs & rel) |
|---|---|---:|---:|---:|---:|
| Stock `cellprofiler:4.2.8` (`--stock`) | 48 parallel Docker shards (CPU) | `493.6 s` | `2.25 FOV/s` | `1.00×` | Reference |
| `cp4-cuda --gpu cpu` | 48 threads (C99 + in-RAM HDF5, **no GPU**) | **`164.5 s`** | `6.75 FOV/s` | **`3.00×`** | `0 / 3,520` (`126.7M` values) |
| `cp4-cuda --gpu cuda:1` | 48 threads + `RTX 6000 Ada` (`sm_89`) | **`104.5 s`** | `10.62 FOV/s` | **`4.72×`** | `0 / 3,520` (`max_abs = 1.14e-6`) |
| `cp4-cuda --gpu cuda:0` | 48 threads + `RTX PRO 6000 Blackwell` (`sm_120`) | **`104.0 s`** | `10.68 FOV/s` | **`4.75×`** | `0 / 3,520` (`max_abs = 1.14e-6`) |

* **Single-FOV latency:** `1.15 s` warm (`1.6 s` cold) vs `10.52 s` warm (`~28 s` cold) in stock CellProfiler 4.2.8 (**`9.1×` warm / `~17–24×` cold speedup**).
* **5-channel plate illumination (`1,110` FOVs):** `12.58 s` via 48-worker `/dev/shm` sequential-float32 map-reduce vs `~65 s` stock (`0.0`-ULP bit-exact `.npy` outputs).
* **Why Ada and Blackwell converge at `~104 s/plate` on 24 cores:** Once all 10 hot kernels run on CUDA (`5.2 GiB` total VRAM across 24 streams), GPU execution is no longer the bottleneck (`96.2%` mean / `99.7%` peak CPU utilization across all 48 threads). As a result, **consumer GeForce RTX 40-series and RTX 50-series GPUs saturate host CPU workers just as effectively as workstation cards**.

### 2. Public Broad JUMP-CP (`cpg0002-jump-scope`, `CPBroadPhenixC1PlaneP1`)²,³

Reproducible with zero AWS credentials directly from the Cell Painting Gallery³ (`s3://cellpainting-gallery`) via [`benchmarks/benchmark_public_jump_cp.py`](benchmarks/benchmark_public_jump_cp.py):

* **48-FOV 4-tier full 25-module benchmark (`12,606` U2OS cells, all `MeasureImageQuality` blur scales enabled):**
  * **5-channel illumination:** `43.14 s` (stock) → **`2.45 s`** (`cp4-cuda illum`, **`17.6×` faster**, **`0.0` max absolute difference** across all 5 `.npy` illumination arrays).
  * **Full 25-module analysis (end-to-end host wall time incl. container startup + 4,720-col CSV merge):** `207.1 s` (48-container stock) → `60.7 s` (`--gpu cpu`, **`3.41×`**) → **`60.1 s`** (`--gpu cuda:1` Ada, **`3.45×`**) / **`59.9 s`** (`--gpu cuda:0` Blackwell, **`3.46×`**); inner worker-pool execution time is `52.3 s` (CPU), `50.0 s` (Ada), and `50.4 s` (Blackwell) vs `199.9 s` stock container stage (`3.72–3.83×`).
  * **Raw CSV parity (`Image.csv` + `Cells.csv` + `Nuclei.csv` + `Cytoplasm.csv`):** **`0 / 4,652` failed numeric columns** (`global_max_abs_diff = 2.80e-5`; single-cell `max_abs_diff <= 7.90e-6`).
* **192-FOV steady-state single-cell extraction (`58,909` U2OS cells, `--disable-image-quality`):**
  * `56.5 s` (`--gpu cpu`, `3.40 FOV/s`) → **`42.5 s`** (`--gpu cuda:1` Ada, `4.52 FOV/s`) / **`42.6 s`** (`--gpu cuda:0` Blackwell, `4.50 FOV/s`).
  * **`4,051 / 4,438` (`91.3%`) numeric columns are `0.000e+00` (0-ULP) bit-identical** between C99 CPU and CUDA across all `58,909` cells (`Cells.csv` `max_abs_diff = 2.76e-14`).

---

## Supported GPUs (Consumer RTX 20/30/40/50-Series to Data Center)

`cp4-cuda compile` inspects `nvcc --list-gpu-arch` and builds a single `~4.8 MB` multi-architecture fatbinary (`_cp_cuda_kernels.so`) covering:

* **`sm_75` (Turing):** GeForce RTX 2060–2080 Ti, Tesla T4
* **`sm_80` / `sm_86` (Ampere):** A100, A30, A40, A10G, RTX A6000, GeForce RTX 3060–3090 Ti
* **`sm_89` (Ada Lovelace):** GeForce RTX 4060–4090, RTX 6000 Ada, L40S, L4
* **`sm_90` (Hopper):** H100, H200, GH200
* **`sm_100` (Blackwell Data Center):** B200, GB200
* **`sm_120` + `compute_120` PTX (Blackwell Consumer & Workstation):** **GeForce RTX 5060 / 5070 / 5070 Ti / 5080 / 5090** and **RTX PRO 6000 Blackwell** (plus PTX JIT forward-compatibility)

**Automatic VRAM stream scaling for 6–12 GB consumer/laptop GPUs:** At startup, the host RPC server queries live free VRAM via `cudaMemGetInfo`, reserves `1.5 GiB` for the OS/display compositor, and budgets `~320 MiB` per CUDA stream (`8–12` streams on 8 GB RTX 4060/5060 cards; `24` streams on `>=16 GB` cards). Any burst exceeding active GPU streams after a `150 ms` bounded wait automatically co-schedules onto the worker's 0-ULP C99 kernel without OOM or stalls.

---

## Installation & Quickstart

### Prerequisites
1. **Container runtime (or local CP 4.2.8):** **Docker Engine / Docker Desktop** (workstations & cloud VMs) **or Apptainer / Singularity** (Slurm & academic HPC clusters — auto-detected via `--backend auto`). The official `cellprofiler/cellprofiler:4.2.8` image (or `.sif`) is pulled automatically on first run.
2. **Python >= 3.9** on the host (`numpy`, `pandas`, `pyarrow`, `scipy`, `Pillow` — works cleanly in Python 3.9–3.13 without `wxPython` or `javabridge`).
3. *(Optional, for CUDA mode)* **NVIDIA Driver** on **Linux (`libcuda.so.1`) or native Windows 11 (Docker Desktop `--gpus all`, zero WSL shell required)**. A portable `manylinux2014` (`GLIBC <= 2.14`, statically linked `--cudart static` + `-static-libstdc++`) 7-architecture CUDA fatbinary is bundled directly inside the package, so **no local CUDA Toolkit or `nvcc` installation is required** on Linux x86_64 or Windows 11 AMD64 (from native PowerShell, Command Prompt, or VS Code Jupyter, `cp4-cuda` automatically spawns the CUDA RPC daemon inside the container via `--gpus all` and sizes `/dev/shm` automatically). Without an NVIDIA GPU (or on macOS), `cp4-cuda` automatically runs in `--gpu cpu` C99 + in-RAM HDF5 mode.

### Install
```bash
pip install git+https://github.com/jedhubbs/cellprofiler-cuda.git

# Inspect detected GPUs, prebuilt fatbinary status, container runtime, and worker budget
cp4-cuda info
```

### Python / Jupyter / Snakemake API
```python
import cellprofiler_cuda

# 1. Run an unmodified .cppipe pipeline (accepts a LoadData CSV path OR a pandas DataFrame directly)
result = cellprofiler_cuda.run(
    cppipe="jump-5ch",           # bundled preset or path to any .cppipe
    load_data=load_data_df,      # pandas DataFrame or "load_data_with_illum.csv"
    output_dir="out/",
    device="auto",               # "cuda:0", "cpu", or "auto" (zero nvcc needed)
    backend="auto",              # auto-detects "docker", "apptainer" (HPC), or "local"
    workers="auto",
    write_parquet=True,
)
print(result.wall_seconds, result.output_csvs, result.fallback_warnings)

# 2. Pure-Python / NumPy post-processing runs natively in-process (71× faster, no container needed)
from cellprofiler_cuda.pycytominer import correlation_threshold
excluded_cols = correlation_threshold(wells_df, features="infer", threshold=0.9)
```

### Easiest CLI Mode: 1-Command Raw Microscope TIFF Folder (`No LoadData.csv Needed`)
Point `cp4-cuda plate` directly at an Opera Phenix/Operetta, ImageXpress, or Yokogawa TIFF folder. Using the bundled JUMP-CP 5-channel preset (`jump-5ch`), it auto-discovers wells/sites/channels, computes bit-exact `.npy` illumination functions, wires `load_data_with_illum.csv`, and extracts merged single-cell CSV + Zstandard Parquet tables:
```bash
# Auto-uses NVIDIA CUDA if available, or seamlessly falls back to accelerated C99 + in-RAM HDF5 (--gpu cpu)
cp4-cuda plate \
  --input-dir /path/to/plate/Images \
  --output-dir /path/to/results
```

### Run Any Custom `.cppipe` Pipeline
```bash
# Optional: auto-generate LoadData CSVs from a raw TIFF folder
cp4-cuda make-load-data --input-dir /path/to/plate/Images --output-dir /path/to/csvs

# 1. Multi-core bit-exact illumination calculation (supports single- or multi-plate CSVs)
cp4-cuda illum \
  --cppipe jump-5ch \
  --load-data /path/to/load_data_illum.csv \
  --output-dir /path/to/illum_out

# 2. Accelerated single-cell analysis (--gpu auto | cuda:0 | cpu; --backend auto | docker | apptainer | local)
cp4-cuda run \
  --cppipe jump-5ch \
  --load-data /path/to/load_data_with_illum.csv \
  --output-dir /path/to/analysis_out \
  --gpu auto \
  --parquet

# 3. Verify column-by-column numerical parity against stock CellProfiler 4.2.8
cp4-cuda verify-parity \
  --ref-dir /path/to/stock_out \
  --test-dir /path/to/analysis_out
```

### Built-In 1-Command Benchmark (Tests Both `--gpu cpu` Fallback & CUDA Against Public JUMP-CP)
```bash
# Downloads 16 stratified 5-channel FOVs from s3://cellpainting-gallery over HTTPS (zero credentials),
# benchmarks Stock CP 4.2.8 vs Accelerated CPU (--gpu cpu) vs CUDA, and verifies all 4,652 columns:
cp4-cuda benchmark --n-fovs 16
```

### Bonus: `71×` Faster Bit-Exact `pycytominer` `correlation_threshold`⁴
```python
from cellprofiler_cuda.pycytominer import correlation_threshold

# Drop-in vectorized replacement for pycytominer.operations.correlation_threshold (Pearson)
excluded_cols = correlation_threshold(level4_wells_df, features="infer", threshold=0.9)
```

---

## Architecture & Numerical Parity Traps Solved

`cellprofiler/cellprofiler:4.2.8` runs Python 3.8 + glibc 2.27 inside Docker without CUDA libraries. Rather than rebuilding a fragile custom container, `cp4-cuda` keeps the **unmodified `cellprofiler/cellprofiler:4.2.8` image** and pairs two native libraries:

1. **Container-side C99 + in-RAM HDF5 (`_cp_kernels.c`, `fast_measurements.py`, `cp_patch.py`, `cp_worker_pool.py`):**
   * Replaces disk-backed per-FOV `h5py` `HDF5Dict` + `os.fsync()` churn with pure-RAM `FastMemoryHDF5Dict`.
   * Pre-imports CellProfiler once before `fork()` so all worker processes share read-only pages via copy-on-write and pull 1 FOV at a time from a dynamic work-stealing queue.
   * Streams object CSV rows directly from C99 (`write_object_csv_f64_i64`, `%.17g`) into per-worker shards without temporary per-FOV CSV parsing.
   * Compiles with `-O3 -mno-avx512f -ffp-contract=off -fno-math-errno` inside `cellprofiler/cellprofiler:4.2.8` to avoid GCC-7.5 AVX-512 reduction bugs.
2. **Host-side zero-copy `/dev/shm` CUDA RPC server (`_cp_cuda_kernels.cu`, `gpu_rpc_server.py`, `gpu_rpc_client.py`):**
   * Container workers write payloads into per-worker `/dev/shm` `mmap` buffers (auto-growing up to `256 MiB` and unlinked on exit/disconnect) and send 68-byte op headers over a Unix domain socket to the host CUDA context.
   * Offloads 10 hot operations: `32×32` SRAM tile-relaxed multi-channel `MeasureGranularity`, L2-resident warp-reduced Costes bisection, CUB `DeviceRadixSort` RWC dense ranks, zero-transcendental LUT Zernike moments, image Haralick GLCM, `disk(r)` speckles/opening, multi-color 2D Felzenszwalb-Huttenlocher EDT, separable Gaussian background illumination, and `RadialDistribution` wedge accumulation.

### Six Subtle CellProfiler 4.2.8 Parity Traps Preserved
1. **Costes float32 rational-boundary bisection:** Matches NumPy 1.24 `float32` threshold comparisons and Python's `((right - left) // (6 / 5)) + left` schedule, delegating `|r| < 1e-4` near-zero denominators to `scipy.stats.pearsonr`.
2. **Zero-FMA Zernike boundary rounding:** Compiles CUDA with `--fmad=false` and explicit `__dmul_rn`/`__dadd_rn` on `r² <= 1.0` unit-circle boundaries while keeping pixel loads in `float32` until FP64 register accumulation (preserving full throughput on 1:64 FP64:FP32 consumer GeForce GPUs).
3. **Row-major C-order RWC tie stability:** Normalizes `-0.0f` and initializes `cub::DeviceRadixSort::SortPairs` indices in strict C row-major order matching `np.lexsort`.
4. **`MeasureGranularity` endpoint grid CSR:** Matches `scipy.ndimage.map_coordinates(..., order=1)` `(new_shape - 1) / (old_shape - 1)` bilinear grid weights to `< 1e-14`.
5. **`0`-ULP `threshold_li` & symmetric `±45°` `Orientation`:** Uses a `1/65536` pigeonhole rangefinder + index-order-preserving 2-way partition feeding NumPy's SIMD `np.mean`, and invokes an OpenBLAS `dgemm` tie-breaker only on near-diagonal (`||θ| - 45°| < 0.01°`) symmetric objects.
6. **Unstable intro-quicksort `Location_MaxIntensity_{X,Y}` ties:** Stock `MeasureObjectIntensity` calls `scipy.ndimage.maximum_position`, whose internal `input.ravel().argsort()` uses unstable intro-quicksort across all foreground pixels. `_cp_kernels.c` detects tied per-object maxima in $O(1)$ (`any_max_tie == 1`) and invokes `scipy.ndimage.maximum_position` only on tied channels for `0`-ULP coordinate parity.

---

### Supported Accelerated Contract & `--stock` Escape Hatch

`cp4-cuda` accelerates `LoadData`-driven CellProfiler 4.2.8 pipelines and fails closed at preflight (with an actionable message pointing to `--stock`) for constructs outside its verified contract:

- **Analysis (`cp4-cuda run` / `plate`):** per-FOV single-cell pipelines using `LoadData` + `ExportToSpreadsheet` (plus per-FOV `Every cycle` / `Sequential numbers` `SaveImages`). Group-scoped `SaveImages` (`First cycle`, `Last cycle`, `Movie/Stack`) on multi-FOV groups are rejected in accelerated preflight and automatically executed as a single shard under `--stock`.
- **Illumination (`cp4-cuda illum`):** `Resize (linear) -> CorrectIlluminationCalculate (Regular) -> Resize (linear) -> SaveImages (Single name, Last cycle)` with arbitrary `LoadData` metadata grouping (`Plate`, `Plate,Well`, etc.), `.npy` or 32-bit float `.tiff` outputs, and fail-closed checks on unresolved metadata tags or filename collisions. Non-standard illumination pipelines should pass `--stock`.
- **Zero-padded metadata:** Both accelerated and `--stock` modes keep leading-zero `LoadData` digit strings (e.g., `Metadata_Plate='000123'`, `Metadata_Site='01'`) as text across CSV, Parquet, and `SaveImages` paths.

---

## Testing

```bash
pytest -v
```

---

## License & Attribution

Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Jed Hubbs`).  
CellProfiler is developed by the Broad Institute (BSD-3-Clause License)¹. Benchmark pipelines in [`benchmarks/pipelines/`](benchmarks/pipelines/) originate from the public Broad Institute JUMP-CP (`cpg0002-jump-scope`) resource²,³.

---

## References

1. Stirling DR, et al. CellProfiler 4: improvements in speed, utility and usability. BMC Bioinformatics. 2021;22:433. PMID: 34507520.
2. Cimini BA, et al. Optimizing the Cell Painting assay for image-based profiling. Nat Protoc. 2023;18:1981-2013. PMID: 37344608.
3. Weisbart E, et al. Cell Painting Gallery: an open resource for image-based profiling. Nat Methods. 2024;21:1775-1777. PMID: 39223397.
4. Serrano E, et al. Reproducible image-based profiling with Pycytominer. Nat Methods. 2025;22:677-680. PMID: 40032995.
