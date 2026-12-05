#!/bin/bash
# One velocity method on one data set (added 2026-12-05): the method script writes velocities, then
# 150_velocity_fate.py turns them into fate probabilities in the data set's feature directory.
# Usage: bash run_vm.sh <velovi|unitvelo|velovae|pyro|celldancer|dynamo> <larry|hsc|reprog> <gpu>
set -u
cd "$(dirname "$0")"
R=$(cd .. && pwd)
S=${VF_SCRATCH:-/dev/shm/vf_velo}
E=${VENV_ROOT:-/dev/shm/vf_envs}
M=$1; SET=$2; G=$3
case $SET in larry) FD=$R/out/feat_all;; hsc) FD=$R/out/feat_ctm;; reprog) FD=$R/out/feat_ctr;; esac
PREP=$S/${SET}_prep.h5ad
OUT=$S/vel_${M}_${SET}.npz
W=$S/work_${M}_${SET}
LOG=$R/logs/vm/${M}_${SET}.log
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=$G
case $M in
  velovi)     PYM=$R/env/bin/python;              ARGS="151_velovi.py $PREP $OUT";            D="veloVI";;
  unitvelo)   PYM=$E/env_unitvelo/bin/python;     ARGS="152_unitvelo.py $PREP $OUT $W";       D="UniTVelo";;
  velovae)    PYM=$E/env_velovae/bin/python;      ARGS="153_velovae.py $PREP $OUT $W";        D="VeloVAE";;
  pyro)       PYM=$E/env_pyro/bin/python;         ARGS="154_pyrovelocity.py $PREP $OUT $W";   D="Pyro-Velocity";;
  celldancer) PYM=$E/env_celldancer/bin/python;   ARGS="155_celldancer.py $PREP $OUT $W --n-jobs ${CD_JOBS:-16}"; D="cellDancer";;
  dynamo)     PYM=$E/env_dynamo/bin/python;       ARGS="156_dynamo.py $PREP $OUT $W";         D="dynamo";;
esac
# cellDancer fits one small network per gene in parallel workers: one thread each. Each worker holds several GB
# (LARRY up to about 10 GB): three runs at 48 workers at once exhausted the 755 GB server (2026-12-05), so
# 16 workers (CD_JOBS) and one cellDancer run at a time.
[ "$M" = celldancer ] && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date) $M $SET gpu $G" > $LOG
$PYM -s $ARGS >> $LOG 2>&1
rc=$?
echo "method exit $rc" >> $LOG
if [ $rc -eq 0 ]; then
  $R/env/bin/python -s 150_velocity_fate.py $PREP $FD cr_velo_$M $OUT "$D" >> $LOG 2>&1
  echo "fate exit $?" >> $LOG
fi
echo "$(date) done" >> $LOG
