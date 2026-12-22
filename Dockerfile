# Self-contained accelerated CellProfiler 4.2.8 runtime image (Docker / Apptainer / Slurm / AWS Batch)
FROM cellprofiler/cellprofiler:4.2.8

COPY cellprofiler_fast /opt/cp4_fast/cellprofiler_fast
RUN gcc -O3 -march=haswell -mno-avx512f -ffp-contract=off -fno-math-errno \
        -Wall -Wextra -shared -fPIC \
        -o /opt/cp4_fast/cellprofiler_fast/kernels/_cp_kernels_cp428.so \
        /opt/cp4_fast/cellprofiler_fast/kernels/_cp_kernels.c -lm

ENV PYTHONPATH="/opt/cp4_fast" \
    OMP_NUM_THREADS="1" \
    OPENBLAS_NUM_THREADS="1" \
    MKL_NUM_THREADS="1" \
    NUMEXPR_NUM_THREADS="1" \
    PYTHONHASHSEED="0" \
    PYTHONUNBUFFERED="1"
