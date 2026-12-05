#!/bin/bash
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # repository root
# Environments for the velocity methods and learned models added 2026-12-05 (reviewers asked for a broader
# comparison): veloVI, Pyro-Velocity, UniTVelo, VeloVAE, scDiffEq, dynamo (venvs on top of env/, which supplies
# torch and the scverse stack) and cellDancer (its own Python 3.9, as its pinned dependencies require).
# VENV_ROOT defaults to a RAM disk because the shared data disk was full; anything there is rebuilt by this
# script. Each environment logs to $VENV_ROOT/<name>.log. Usage: install_velocity_methods.sh [name ...]
set -u
R=$ROOT
E=${VENV_ROOT:-/dev/shm/vf_envs}
mkdir -p "$E/tmp"
export TMPDIR=$E/tmp
venv () {  # venv <name> <pip args...>: venv on top of env/ (system site packages)
  local n=$1; shift
  (
    export PIP_CACHE_DIR=$E/pipcache_$n
    $R/env/bin/python -m venv --system-site-packages "$E/$n"
    "$E/$n/bin/pip" install -q --upgrade pip
    "$E/$n/bin/pip" install "$@"
    echo "pip exit $?"
  ) > "$E/$n.log" 2>&1
}
want () { [ -z "$SEL" ] || [[ " $SEL " == *" $1 "* ]]; }
SEL=" $* "
[ "$SEL" = "  " ] && SEL=""
want env_velovi    && venv env_velovi velovi==0.3.1 &
# Pyro-Velocity 0.4.5 imports scvi.model.base._utils (gone in scvi-tools 1.2), and scvi-tools 1.1.6 needs a JAX
# from before 0.4.36; these pins are the set that imports (checked 2026-12-05). scvi-tools 1.1.6 declares
# numpy<2, so pip cannot take the set with NumPy 2 in one call (ResolutionImpossible, 2026-12-06); as on
# 2026-12-05 the pins go in first and the venv's own NumPy 1.x is then removed, so env/'s NumPy 2.x is used.
pyro_env () {
  venv env_pyro pyrovelocity==0.4.5 "scvi-tools==1.1.6" "jax==0.4.35" "jaxlib==0.4.35" "flax==0.10.2"     "numpyro==0.16.1" "chex==0.1.87" "optax==0.2.4" "orbax-checkpoint==0.10.2" "altair==5.4.1"
  (
    "$E/env_pyro/bin/pip" uninstall -y numpy
    "$E/env_pyro/bin/python" -c "import numpy, jax, scvi, pyrovelocity; from pyrovelocity.tasks.train import train_model; print('imports', numpy.__version__, jax.__version__, scvi.__version__)"
    echo "pip exit $?"
  ) >> "$E/env_pyro.log" 2>&1
}
want env_pyro      && pyro_env &
want env_unitvelo  && venv env_unitvelo unitvelo==0.2.5.2 "tensorflow==2.22.0" "tf_keras~=2.22.0" &   # Keras 2 API
want env_velovae   && venv env_velovae velovae==0.1.2 &
want env_scdiffeq  && venv env_scdiffeq scdiffeq==1.1.5 "POT==0.9.5" &   # POT for the W2 fit check (110_common)
want env_dynamo    && venv env_dynamo dynamo-release==1.5.3 h5py &
if want env_celldancer; then
  (
    export PIP_CACHE_DIR=$E/pipcache_celldancer CONDA_PKGS_DIRS=$E/condapkgs
    conda create -y -q -p "$E/env_celldancer" -c conda-forge --override-channels python=3.9 pip
    # celldancer pins its direct dependencies exactly but not theirs, and pip's resolver backtracks for hours
    # through releases that need a newer NumPy; so it goes in without dependencies and they are pinned here
    # (versions current in late 2021, compatible with its numpy 1.20.3; checked 2026-12-05)
    "$E/env_celldancer/bin/pip" install --no-deps celldancer==1.1.7
    "$E/env_celldancer/bin/pip" install "torch==1.10.0" "pytorch-lightning==1.5.2" "torchmetrics==0.6.0"       "tensorboard==2.7.0" "protobuf==3.19.6" "fsspec==2021.11.1" "numpy==1.20.3" "pandas==1.3.4" "anndata==0.8.0"       "h5py==3.6.0" "tqdm==4.62.3" "scikit-learn==1.0.1" "scipy==1.7.2" "joblib==1.1.0" "scikit-image==0.19.2"       "tifffile==2021.11.2" "imageio==2.13.5" "networkx==2.6.3" "PyWavelets==1.2.0" "pillow==9.0.1"       "statsmodels==0.13.1" "matplotlib==3.5.3" "seaborn==0.11.2" "datashader==0.14.0" "numba==0.54.1"       "llvmlite==0.37.0" "dask==2021.11.2" "xarray==0.20.1" "bokeh==2.4.2" "bezier==2021.2.12"       "umap-learn==0.5.2" "pynndescent==0.5.5" "setuptools==59.5.0" "setuptools-scm==6.3.2"
    echo "pip exit $?"
  ) > "$E/env_celldancer.log" 2>&1 &
fi
wait
for n in env_velovi env_pyro env_unitvelo env_velovae env_scdiffeq env_dynamo env_celldancer; do
  [ -f "$E/$n.log" ] && echo "$n: $(grep 'pip exit' "$E/$n.log" | tail -1)"
done
