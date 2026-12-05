#!/bin/bash
# 158: checks of Pyro-Velocity on LARRY, the one pair above the walk after the Holm correction (added
# 2026-12-06): Pyro-Velocity rerun with seed 42 (the main run's; its velocities were on the RAM disk wiped by the
# 2026-12-05 reboot and are needed for the controls) and seeds 0, 1, 2; then the three controls of 158 and the
# scores. Needs $VENV_ROOT/env_pyro (install_velocity_methods.sh env_pyro) and the LARRY prep object of 149.
# Usage: bash run_158.sh <gpu seed 42> <gpu seed 0> <gpu seed 1> <gpu seed 2>
cd "$(dirname "$0")"
R=$(cd .. && pwd)
E=${VENV_ROOT:-/dev/shm/vf_envs}
S=${VF_SCRATCH:-/dev/shm/vf_velo}
C=$R/out/pyro_check
mkdir -p $C $R/logs/vm
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
PREP=$S/larry_prep.h5ad
seed () {  # gpu seed
  local L=$R/logs/vm/158_pyro_s$2.log
  CUDA_VISIBLE_DEVICES=$1 $E/env_pyro/bin/python -s 154_pyrovelocity.py $PREP $S/vel_pyro_larry_s$2.npz \
    $S/work_pyro_larry_s$2 --seed $2 > $L 2>&1
  echo "method exit $?" >> $L
  $R/env/bin/python -s 150_velocity_fate.py $PREP $C pyro_seed$2 $S/vel_pyro_larry_s$2.npz "Pyro-Velocity, seed $2" >> $L 2>&1
  echo "fate exit $?" >> $L
}
seed $1 42 &
seed $2 0 &
seed $3 1 &
seed $4 2 &
wait
L=$R/logs/vm/158_controls.log
$R/env/bin/python -s 158_pyro_check.py controls $PREP $S/vel_pyro_larry_s42.npz $S/pyro_controls > $L 2>&1
for k in ms shuffled ss_state; do
  $R/env/bin/python -s 150_velocity_fate.py $PREP $C control_$k $S/pyro_controls/$k.npz "Pyro-Velocity control: $k" >> $L 2>&1
  echo "$k fate exit $?" >> $L
done
$R/env/bin/python -s 158_pyro_check.py score $R/out/feat_all $R/out/d2_labels.tsv $C $R/out/pyro_check.csv \
  > $R/logs/vm/158_score.log 2>&1
echo "score exit $?" >> $R/logs/vm/158_score.log
