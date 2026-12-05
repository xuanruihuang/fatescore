#!/bin/bash
# scDiffEq under the learned-model protocol (157), one chain per data set (added 2026-12-05).
# Usage: bash run_157.sh <gpu_larry> <gpu_ctm> <gpu_ctr>
cd "$(dirname "$0")"
R=$(cd .. && pwd)
E=${VENV_ROOT:-/dev/shm/vf_envs}
S=${VF_SCRATCH:-/dev/shm/vf_velo}
PY=$E/env_scdiffeq/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0
# reprogramming: 2,000 start cells per simulation call, since carrying all of them from day 3 to day 21 at once
# needs more than a 32 GB GPU (2026-12-05; the run was resumed from its saved model, see 157's docstring)
one () {  # gpu h5ad featdir tag [extra args]
  CUDA_VISIBLE_DEVICES=$1 $PY -s 157_scdiffeq.py $2 $3 $S/work_scdiffeq_$4 ${@:5} > $R/logs/vm/157_scdiffeq_$4.log 2>&1
  echo "exit $?" >> $R/logs/vm/157_scdiffeq_$4.log
}
one $1 $R/data/larry_invitro_adata_sub_raw.h5ad $R/out/feat_all larry &
one $2 $R/data/ctmulti/hsc_rna.h5ad $R/out/feat_ctm ctm &
one $3 $R/data/ctmulti/reprog_rna.h5ad $R/out/feat_ctr ctr --chunk 2000 &
wait
