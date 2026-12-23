# cellprofiler-fast

[![PyPI](https://img.shields.io/pypi/v/cellprofiler-fast)](https://pypi.org/project/cellprofiler-fast/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25525681.svg)](https://doi.org/10.5281/zenodo.25525681)

Run CellProfiler 4.2.8¹ pipelines about 17× faster than stock CellProfiler on the same computer, or about 20× with an NVIDIA GPU (full Cell Painting pipeline, see [Speed](#speed)). The pipeline runs inside the official `cellprofiler/cellprofiler:4.2.8` container. It finds the same cells and objects as stock CellProfiler, and every measurement agrees to within 1 part in 100,000 (details under [Do I get the same results?](#do-i-get-the-same-results-as-stock-cellprofiler)).

If a pipeline isn't supported, `--stock` runs ordinary CellProfiler 4.2.8 through the same commands, so trying it costs nothing.

> Independent project. Not affiliated with or endorsed by the Broad Institute or the CellProfiler team. Version 0.3.0.

---

## Will it run my pipeline?

| Your pipeline | What happens |
|---|---|
| A CellProfiler 4.2.8 `.cppipe` that loads images with **LoadData** (a CSV listing the images) and exports results with **ExportToSpreadsheet**, processing each field of view on its own | Accelerated. This covers Cell Painting / JUMP-style analysis pipelines. |
| The same, built in the GUI with **Images / Metadata / NamesAndTypes / Groups** instead of LoadData | Not yet. Generate a CSV with `cp4-fast make-load-data` and replace those four input modules with a LoadData module. |
| An illumination pipeline of the form `Resize → CorrectIlluminationCalculate (Regular, All: Across cycles) → Resize → SaveImages` | Accelerated; maps are bit-identical to stock. Other illumination designs are rejected up front with a message pointing to `--stock`. |
| `SaveImages` that writes once per group (`First cycle`, `Last cycle`, `Movie/Stack`) on groups of more than one image | Rejected in accelerated mode; `--stock` runs it in parallel, split at group boundaries (or as one process if there is a single group). |
| Modules that combine several image sets within a group (for example `TrackObjects`, `MakeProjection`, or `CorrectIlluminationCalculate` set to "All" inside an analysis pipeline) | Detected automatically using CellProfiler's own definition. Accelerated mode rejects them up front with a message pointing to `--stock`. `--stock` reproduces a single CellProfiler run, in parallel where that's safe. |

Any CellProfiler 4.2.8 module can appear in an accelerated pipeline. The heaviest operations (including `MeasureImageQuality`, granularity, colocalization, texture, Zernike, morphology, and segmentation) have fast C and CUDA implementations; every other module runs CellProfiler's own code.

Two defaults differ from running the `.cppipe` yourself:

- `OverlayOutlines` and outline-image `SaveImages` are switched off, because they are slow and change no measurements. Use `--keep-outlines` to keep them.
- Any `CreateBatchFiles` module is switched off, because it stops a headless run before any images are processed.

---

## Install

### Windows (portable zip — no Docker, no Python/Java install, no admin rights)

1. Download **`cellprofiler-fast-win64.zip`** from the [latest GitHub Release](https://github.com/jedhubbsBCH/cellprofiler-fast/releases/latest).
2. Right-click → **Extract All…** to any folder you can write to (for example `Documents\cellprofiler-fast`).
3. Double-click **`cellprofiler-fast.bat`** (or **`cellprofiler-fast.vbs`**) to open the desktop launcher, pick your Images folder and Output folder, and click **Run Plate** — or run `cp4-fast.bat` from Command Prompt / PowerShell.

The portable bundle ships standalone Python 3.9, a portable OpenJDK 11 JRE, CellProfiler `4.2.9`, and the prebuilt Windows x64 C99 kernel DLL (`_cp_kernels_cp428_*.dll`), verified against stock CellProfiler `4.2.9` on Windows x64 (`0 / 4,652` failed columns, max abs diff `6.9 × 10⁻⁶`).

### Linux / macOS / HPC (`pip install`)

Requirements:

- **Linux x86-64** with **Docker** (primary benchmarked setup). Apptainer/Singularity (HPC), Windows 11 with Docker Desktop, and macOS (CPU mode) are also supported.
- **Python 3.9 or newer** on the host.
- **Optional:** an NVIDIA GPU and driver. The CUDA kernels ship inside the package, so no CUDA Toolkit is needed.

```bash
pip install cellprofiler-fast
cp4-fast info        # shows detected CPUs, GPUs, container runtime, and worker count
```

The first containerized run pulls `cellprofiler/cellprofiler:4.2.8` (default). CellProfiler `4.2.9` is also verified (`46/46` tests pass): set `CP_FAST_DOCKER_IMAGE=cellprofiler/cellprofiler:4.2.9`.

---

## Quickstart

**A folder of microscope TIFFs, using the bundled JUMP Cell Painting pipelines:**

```bash
cp4-fast plate --input-dir /path/to/plate/Images --output-dir /path/to/results
```

This finds the wells, sites and channels, computes the illumination maps, and runs the analysis. It writes merged `Image.csv`, `Cells.csv`, `Nuclei.csv` and `Cytoplasm.csv` files plus Parquet copies.

**Point-and-click desktop window (no command line):**

```bash
cp4-fast-gui          # or: cp4-fast gui
```

Pick an Images folder, keep the bundled JUMP pipeline (or pick a custom `.cppipe`), pick an Output folder, and click **Run Plate**. On Windows, the package also bundles a prebuilt x64 C99 DLL (`_cp_kernels_cp428_*.dll`), `spawn` worker-pool support, and a portable zero-Docker zip builder (`scripts/build_windows_portable.py`).

**Your own pipelines:**

```bash
cp4-fast make-load-data --input-dir /path/to/plate/Images --output-dir csvs/   # if you don't have LoadData CSVs yet
cp4-fast illum --cppipe my_illum.cppipe    --load-data csvs/load_data_illum.csv      --output-dir illum/
cp4-fast run   --cppipe my_analysis.cppipe --load-data csvs/load_data_with_illum.csv --output-dir results/ --parquet
```

**Not supported, or you want a reference run:** add `--stock`. This runs standard CellProfiler 4.2.8 (with zero-padded metadata preserved as text), split across containers wherever that can't change the results.

**Check a run against stock yourself:**

```bash
cp4-fast verify-parity --ref-dir stock_results/ --test-dir results/
```

**From Python or Jupyter:**

```python
import cellprofiler_fast

result = cellprofiler_fast.run(
    cppipe="my_analysis.cppipe",            # or the bundled "jump-5ch"
    load_data="load_data_with_illum.csv",   # or a pandas DataFrame
    output_dir="results/",
    device="auto",                          # "cpu", "cuda:0", ...
    write_parquet=True,
)
print(result.wall_seconds, result.output_csvs)
```

---

## Do I get the same results as stock CellProfiler?

Same objects, and the same measurements to within floating-point rounding. Not bit-for-bit identical.

In a 24-field verification run on the public JUMP-CP dataset (`cpg0002-jump-scope`, plate `CPBroadPhenixC1PlaneP1`)²,³ through the bundled analysis pipeline (7,379 cells and 4,638 numeric measurement columns in total):

- **Stock CellProfiler is fully reproducible.** Two stock runs agree bit for bit in every column, so any difference below comes from cellprofiler-fast.
- **Segmentation is identical.** Every image has the same number of cells, nuclei and cytoplasm objects, and every object has exactly the same area, centroid and bounding box.
- **Measurements agree to at least 5 significant digits.**
  - The largest relative difference in any value is 9.1 × 10⁻⁶ (an image-level granularity measurement). For single-cell values it is 3.3 × 10⁻⁶.
  - Where stock reports a value at or near zero, the absolute difference is at most 2.1 × 10⁻⁸.
  - The largest absolute difference anywhere is 2.2 × 10⁻⁵.
- **Exact matches:** 37% of individual values and 18% of columns are bit-identical. The rest differ because sums are accumulated in a different order. 83% of columns agree to within 1 part in 10¹².
- **Well-level profiles** (the median of each feature per well) agree to within 6 × 10⁻⁸ relative.
- **GPU mode is bit-identical to CPU mode.** All 4,638 columns match exactly between CPU mode, the RTX 6000 Ada and the RTX PRO 6000 Blackwell, and repeated GPU runs match each other exactly.
- **Illumination maps** are bit-identical to stock.

The 48-field benchmark below shows the same pattern: 0 of 4,652 columns outside a tolerance of 10⁻⁴, 847 bit-identical columns, and a largest absolute difference of 2.8 × 10⁻⁵. `cp4-fast verify-parity` reports a column as failing only when it differs by more than 10⁻⁴ both absolutely and relatively.

---

## Speed

All timings were measured on one workstation: Intel Xeon w7-2495X (24 cores / 48 threads, 503 GB RAM). The baseline is stock CellProfiler 4.2.8 split across 48 containers on the same machine, which is what `--stock` does. Raw timings and parity reports are in [`benchmarks/results/`](benchmarks/results/).

Both datasets use the bundled JUMP-style 5-channel analysis pipeline, including `MeasureImageQuality` (blur, saturation, and intensity metrics plus thresholds). Most Broad Cell Painting analysis pipelines include this module, as do all of its QC pipelines and the JUMP production pipeline. Runs were sequential on an otherwise idle machine; the GPU is an RTX PRO 6000 Blackwell.

**Public JUMP-CP, 48 fields of view, 5 channels, 1080×1080 (12,606 cells):**

| | Stock (48 containers) | CPU mode | + GPU |
|---|---:|---:|---:|
| Analysis | 201 s | 11.7 s (17.3×) | 10.3 s (19.5×) |
| Analysis + CSV merge | 203 s | 13.4 s (15.2×) | 12.0 s (16.9×) |
| Illumination (5 channels) | 42.2 s | 2.6 s (16×) | |

All 4,652 columns pass parity against stock (847 bit-identical, largest absolute difference 2.8 × 10⁻⁵); CPU and GPU mode give identical output.

**Internal neuronal Cell Painting plate (Opera Phenix), 1,110 fields of view.** This dataset is not public.

| | Stock (48 containers) | CPU mode | + GPU |
|---|---:|---:|---:|
| Full pipeline | 2,594 s (43 min) | 135 s (19.2×) | 108 s (24.0×) |
| Same, `MeasureImageQuality` removed | 1,843 s | 109 s (17.0×) | 82 s (22.4×) |

Most of the gain comes from CPU-side changes and needs no GPU:

- one long-lived CellProfiler process per core, instead of a fresh container per batch;
- in-memory measurement storage, instead of a temporary HDF5 file per image;
- exact C implementations of the heaviest measurements, including `MeasureImageQuality`.

On the large plate a GPU adds about 1.25× on the full pipeline and about 1.3× without `MeasureImageQuality`, which runs on the CPU in both modes. The CPU is the limit in GPU mode too, so an earlier version ran equally fast on the Ada and Blackwell cards.

To reproduce the public numbers on your own machine (downloads from the Cell Painting Gallery, no credentials needed):

```bash
cp4-fast benchmark --n-fovs 16
```

---

## Reproducibility and audit trail

`cp4-fast plate` is designed so that a result folder can be trusted or is left untouched:

- It records a SHA-256 hash of every input image when the run starts. It re-checks all of them after illumination and after analysis, and refuses to publish if any image changed or disappeared.
- It lists the plate's images once and uses that frozen list for both illumination and analysis, so images still arriving from the microscope can't make the two steps disagree.
- It writes all outputs to a hidden staging folder inside the output directory and moves them into place only after every check passes. If a run fails, previous results in the output folder are left as they were. If the move itself fails partway, it is rolled back (and if rollback itself cannot restore a file, the backup directory is preserved and reported for manual recovery).
- It writes a JSON receipt (`cp4_fast_receipt.json`, `cp4_fast_plate_receipt.json`) recording the container image, backend, device, worker count, timings and tables.
- It keeps zero-padded metadata such as plate `000123` or site `01` as text in CSV, Parquet and saved-image paths, in both accelerated and `--stock` modes.

---

## GPUs

The bundled CUDA library is built for compute capability 7.5–12.0:

- Turing: RTX 20-series, T4
- Ampere: A100, A10G, RTX 30-series
- Ada: RTX 40-series, L4, L40S
- Hopper: H100
- Blackwell: B200, RTX 50-series, RTX PRO 6000

**Tested so far:** RTX 6000 Ada and RTX PRO 6000 Blackwell, both bit-identical to CPU mode. Reports from other cards are welcome.

---

## Limitations and known issues

- **Pipelines that combine image sets within a group run unaccelerated.** `--stock` handles them. `MakeProjection`, `TrackObjects`, `Tile` across cycles, `CorrectIlluminationCalculate` "All: Across cycles" and per-group `SaveImages` give identical results whether groups share a CellProfiler run, so they still use every core, split at group boundaries. `CorrectIlluminationCalculate` "All: First cycle", `RescaleIntensity` with all-images ranges, and `UntangleWorms` training give different results when groups share a run, so they run as one CellProfiler process.
- **GUI-style input modules aren't supported yet.** Pipelines that use Images / Metadata / NamesAndTypes / Groups fail at run time with an unclear error; convert them to LoadData as described above.
- **CellProfiler 4.2.8 and 4.2.9** are supported (`4.2.8` default container, `4.2.9` via `CP_FAST_DOCKER_IMAGE=cellprofiler/cellprofiler:4.2.9` and bundled in `cellprofiler-fast-win64.zip`).
- **2D images only** in the accelerated path.
- **Benchmarks:** one workstation, two datasets. Throughput on other hardware, especially with fewer CPU cores, will differ.

---

## How it works (for developers)

cellprofiler-fast keeps the official CellProfiler 4.2.8 container image unchanged and patches CellProfiler at runtime:

- **Inside the container:**
  - CellProfiler is loaded once, then forked into one worker per core. Workers pull fields of view from a shared queue.
  - Per-image measurements are kept in memory instead of a temporary HDF5 file.
  - Object tables are streamed straight to CSV from C.
  - `MeasureImageQuality`: Haralick correlation, focus-score grid reductions, power-spectrum radial binning, and intensity medians run in exact C99 or exact NumPy equivalents.
- **On the host:** an optional CUDA server receives work from the container through shared memory. About ten heavy operations are offloaded:
  - granularity, Costes colocalization, rank-weighted colocalization;
  - Zernike moments, Haralick texture;
  - morphological opening, distance transforms, Gaussian background;
  - radial distribution.

  Each has a C fallback that is used when no GPU is present or the GPU is busy.
- **Matching stock:** making the results agree with stock required reproducing several CellProfiler and SciPy details exactly. These include threshold bisection order in Costes colocalization, the rounding at the edge of the unit circle in Zernike moments, tie-breaking in sorts and in `maximum_position`, NumPy floor-division quantization in `MeasureImageQuality`, and the bilinear grid in granularity. The code comments in `cellprofiler_fast/kernels/` document each one.

### Bonus: faster `pycytominer` correlation filtering

`cellprofiler_fast.pycytominer.correlation_threshold` is a vectorized drop-in for `pycytominer.operations.correlation_threshold` (Pearson)⁴ that returns the same excluded features. It runs in-process; no container is needed.

---

## Testing

```bash
pytest -v
```

The suite runs stock and accelerated CellProfiler side by side on synthetic and public JUMP-CP images. It needs Docker, and the GPU tests need an NVIDIA GPU.

---

## Citing and license

If you use cellprofiler-fast, please cite CellProfiler¹ and this software via Zenodo concept DOI (`10.5281/zenodo.25525681`, resolving to the latest version), GitHub's **"Cite this repository"** button (backed by [CITATION.cff](CITATION.cff)), or the BibTeX entry below:

```bibtex
@software{hubbs_2026_cellprofiler_fast,
  author       = {Hubbs, Jed},
  title        = {{cellprofiler-fast: Drop-in C99 and Optional CUDA Accelerator for CellProfiler 4.2.8}},
  year         = {2026},
  month        = dec,
  version      = {v0.3.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25525681},
  url          = {https://doi.org/10.5281/zenodo.25525681}
}
```

Released under the [MIT License](LICENSE) (Copyright © 2026 Jed Hubbs). CellProfiler is developed by the Broad Institute under the BSD-3-Clause license¹. The benchmark pipelines in [`benchmarks/pipelines/`](benchmarks/pipelines/) come from the public JUMP-CP `cpg0002-jump-scope` resource²,³.

Issues and questions: open a GitHub issue.

---

## References

1. Stirling DR, et al. CellProfiler 4: improvements in speed, utility and usability. BMC Bioinformatics. 2021;22:433. PMID: 34507520.
2. Cimini BA, et al. Optimizing the Cell Painting assay for image-based profiling. Nat Protoc. 2023;18:1981-2013. PMID: 37344608.
3. Weisbart E, et al. Cell Painting Gallery: an open resource for image-based profiling. Nat Methods. 2024;21:1775-1777. PMID: 39223397.
4. Serrano E, et al. Reproducible image-based profiling with Pycytominer. Nat Methods. 2025;22:677-680. PMID: 40032995.
