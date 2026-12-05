#!/bin/bash
# 158 controls for cellDancer on LARRY (added 2026-12-06): above the walk per pair (+0.020 [0.001, 0.041]),
# not after the Holm correction. Its expression state is the shared moments (155), so of the three controls of
# run_158.sh only 'shuffled' is informative ('ms' and 'ss_state' reproduce the main run and scVelo's steady state);
# all three are run for symmetry, from the main run's velocities (vel_celldancer_larry.npz of run_vm.sh).
# Usage: bash run_158_cd.sh   (after run_158.sh, which it re-scores)
cd "$(dirname "$0")"
R=$(cd .. && pwd)
S=${VF_SCRATCH:-/dev/shm/vf_velo}
C=$R/out/pyro_check
mkdir -p $C
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
PREP=$S/larry_prep.h5ad
L=$R/logs/vm/158_cd_controls.log
$R/env/bin/python -s 158_pyro_check.py controls $PREP $S/vel_celldancer_larry.npz $S/celldancer_controls > $L 2>&1
for k in ms shuffled ss_state; do
  $R/env/bin/python -s 150_velocity_fate.py $PREP $C cd_control_$k $S/celldancer_controls/$k.npz "cellDancer control: $k" >> $L 2>&1
  echo "$k fate exit $?" >> $L
done
