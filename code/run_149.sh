#!/bin/bash
# Velocity methods, step 1 (added 2026-12-05): the shared prep object per data set (149), the check that it
# reproduces the existing steady-state kernel, and scVelo's stochastic model through the kernel (150).
# Prep objects go to $VF_SCRATCH (default /dev/shm/vf_velo). Usage: bash run_149.sh
set -u
cd "$(dirname "$0")"
R=$(cd .. && pwd)
S=${VF_SCRATCH:-/dev/shm/vf_velo}
PY=${PY:-$R/env/bin/python}
mkdir -p "$S" "$R/logs/vm"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0
one () {  # one <set> <featdir> <h5ad> [solo args]
  local set=$1 fd=$2 h5=$3; shift 3
  $PY -s 149_velocity_prep.py $set $h5 $fd $S/${set}_prep.h5ad "$@" > $R/logs/vm/149_$set.log 2>&1 || { echo "$set prep failed"; return 1; }
  mkdir -p $S/check_$set
  $PY -s 150_velocity_fate.py $S/${set}_prep.h5ad $S/check_$set cr_chk_velocity_ss layer:vel_det "scVelo steady state (check)" >> $R/logs/vm/149_$set.log 2>&1
  $PY -s 150_velocity_fate.py $S/${set}_prep.h5ad $fd cr_velo_sto layer:vel_sto "scVelo stochastic model" >> $R/logs/vm/149_$set.log 2>&1
  echo "$set exit $?"
}
one larry $R/out/feat_all $R/data/larry_invitro_adata_sub_raw.h5ad &
one hsc $R/out/feat_ctm $R/data/ctmulti/hsc_rna.h5ad $R/out/ctm_velo/solo $R/code/147_ctm_runs.tsv $R/data/ctmulti &
one reprog $R/out/feat_ctr $R/data/ctmulti/reprog_rna.h5ad $R/out/ctm_velo/solo $R/code/147_ctm_runs.tsv $R/data/ctmulti &
wait
$PY - <<'PY'
import numpy as np, json, os
R = os.path.abspath(".."); S = os.environ.get("VF_SCRATCH", "/dev/shm/vf_velo")
for s, fd in (("larry", "feat_all"), ("hsc", "feat_ctm"), ("reprog", "feat_ctr")):
    p = os.path.join(S, "check_" + s, "cr_chk_velocity_ss.npy")
    if not os.path.exists(p):
        print(s, "no check output"); continue
    new = np.load(p)
    pops = json.load(open(p[:-4] + "_log.json"))["populations"]
    if s == "larry":
        old = np.load(os.path.join(R, "out", fd, "nm_cr_lad_velocity_ss.npy")).ravel()
        i, j = pops.index("Neutrophil"), pops.index("Monocyte")
        t = new[:, i] + new[:, j]
        new = np.where(t > 0, new[:, i] / np.where(t > 0, t, 1), 0.5)
    else:
        old = np.load(os.path.join(R, "out", fd, "cr_lad_velocity_ss.npy"))
    print("%s steady-state check: max |new - existing| %.2e, r %.6f" % (s, np.abs(new - old).max(),
          np.corrcoef(new.ravel(), old.ravel())[0, 1]))
PY
