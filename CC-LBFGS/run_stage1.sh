#!/bin/bash
# Stage 1: sensitivity of CC-LBFGS to the mixing cap eta_bar, together with the
# multi-secant-only, log-centering-only and fixed-weight variants, on CUTEst,
# regularized logistic regression and sparse signal recovery (maxit = 2000).
# Only iteration and evaluation counts are used from this stage (no repeated timing).
#
#   bash run_stage1.sh /path/to/libsvm [output_folder]
#
# Variants: CC-eta0 (multi-secant estimate only), CC-eta0.1, CC-eta0.25,
#           CC-eta0.5, CC-eta0.75, CC-fix0.5 (fixed eta = 0.5),
#           CC-LC (fixed eta = 1, log-centered estimate only); L-BFGS as reference.
# Note: in the result files shipped in results/stage1_results the variant
# CC-eta0.5 is labelled "CC-LBFGS" (eta_bar = 0.5 was the default when stage 1 was run).
set -e
export PYTHONUNBUFFERED=1
# one BLAS thread per process
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
DATA=${1:-./libsvm}
OUT=${2:-stage1_results}
JOBS=${JOBS:-12}
ALGS="L-BFGS CC-eta0 CC-eta0.1 CC-eta0.25 CC-eta0.5 CC-eta0.75 CC-fix0.5 CC-LC"
mkdir -p "$OUT"

python run_compare.py --all --max-iter 2000 --jobs "$JOBS" --resume \
       --algorithms "$(echo $ALGS | tr ' ' ',')" --out "$OUT/stage1_cutest.csv"
python run_logistic.py --data-dir "$DATA" --algorithms $ALGS --repeats 1 \
       --maxit 2000 --out "$OUT/results_logistic_eta"
python run_basis_pursuit.py --algorithms $ALGS --instances 20 --repeats 1 \
       --maxit 2000 --out "$OUT/results_bp_eta"
echo "stage 1 done: $OUT"
