#!/bin/bash
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # repository root
# Palantir and pyVIA in their own environment (Appendix D; versions used: palantir 1.4.6, pyVIA 0.2.4)
set -u
R=$ROOT
export TMPDIR=$R/ext/tmp PIP_CACHE_DIR=$R/ext/pipcache
mkdir -p $TMPDIR
$R/env/bin/python -m venv $R/ext/env_traj
P=$R/ext/env_traj/bin/pip
$P install -q --upgrade pip
$P install -q palantir==1.4.6 pyVIA==0.2.4 s-gd2 dask scikit-image
rc=$?
echo "pip exit $rc"
$R/ext/env_traj/bin/python -c "import palantir, pyVIA; print('import ok', palantir.__version__)"
