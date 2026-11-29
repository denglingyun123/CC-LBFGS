#!/bin/bash
# Stage 2 (default eta_bar = 0.25, maxit = 2000):
#   (1) CUTEst: main comparison, single-pair baselines, ablation and sensitivity
#       (tau, memory m, global bounds); counts only, run in parallel
#   (2) logistic regression and sparse recovery: main comparison and baselines,
#       serial runs with one BLAS thread and repeated CPU timing
#
#   bash run_stage2.sh /path/to/libsvm [output_folder]
#   JOBS=20 bash run_stage2.sh ...      # more parallel CUTEst workers
#
# The eta_bar grid, CC-eta0 (multi-secant only) and CC-LC (log-centering only)
# are run in stage 1 and are not repeated here.
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
DATA=${1:-./libsvm}
OUT=${2:-stage2_results}
JOBS=${JOBS:-12}
mkdir -p "$OUT"

MAIN="L-BFGS LBFGSM L-BFGS-D CC-LBFGS"
BASE="L-BFGS-C L-BFGS-BB1 L-BFGS-GM L-BFGS-CL"
ABL="CC-fix0.25 CC-noproj"
SENS="CC-tau0.5 CC-tau0.7 CC-tau1 CC-m3 CC-m10 CC-m20 L-BFGS-m3 L-BFGS-m10 L-BFGS-m20 CC-b6 CC-b3"

# (1) CUTEst (unconstrained problems with 2 <= n <= 10000)
python run_compare.py --all --max-iter 2000 --jobs "$JOBS" --resume \
       --algorithms "$(echo $MAIN $BASE $ABL $SENS | tr ' ' ',')" --out "$OUT/stage2_cutest.csv"

# (2) applications, serial, repeated timing (machine otherwise idle)
python run_logistic.py --data-dir "$DATA" --algorithms $MAIN $BASE --repeats 5 \
       --maxit 2000 --out "$OUT/results_logistic_s2"
python run_basis_pursuit.py --algorithms $MAIN $BASE --instances 20 --repeats 3 \
       --maxit 2000 --out "$OUT/results_bp_s2"
echo "stage 2 done: $OUT"
