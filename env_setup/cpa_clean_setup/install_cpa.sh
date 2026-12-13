#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ "${CONDA_DEFAULT_ENV:-}" != "cpa" ]]; then
    echo "Activate the fresh cpa environment first: mamba activate cpa" >&2
    exit 1
fi

export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cpu

python - <<'PY'
import platform, sys
assert sys.version_info[:3] == (3, 10, 16), sys.version
assert platform.system() == "Linux" and platform.machine() == "x86_64"
print("Installing into:", sys.executable)
PY

# All third-party Python dependencies are exact-version and SHA256 locked.
python -m pip install --require-hashes \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r requirements-cu128.lock

cpa_build_dir="$(mktemp -d -t cpa-build.XXXXXXXX)"
trap 'rm -rf -- "$cpa_build_dir"' EXIT

# Keep CPA from the same GitHub repository, at a fixed revision.
git clone --quiet --no-checkout https://github.com/theislab/cpa.git "$cpa_build_dir/cpa"
git -C "$cpa_build_dir/cpa" checkout --quiet --detach fbd7c0250edc23eff003a10c99655579c53afd63
python patch_cpa_metadata.py "$cpa_build_dir/cpa"
git -C "$cpa_build_dir/cpa" diff -- pyproject.toml > applied-cpa-metadata.patch

# Save the exact custom wheels, so reconstruction does not need a rebuild.
mkdir -p built-wheels
python -m pip wheel --no-deps --no-build-isolation \
    --wheel-dir built-wheels "$cpa_build_dir/cpa" ./runtime_support
python -m pip install --no-deps \
    built-wheels/cpa_tools-0.8.8+blackwell.1-py3-none-any.whl \
    built-wheels/cpa_runtime_support-0.1.0-py3-none-any.whl

python -m pip check
python -m ipykernel install --user --name cpa --display-name "Python (cpa)"
python - <<'PY'
import json
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager
directory = KernelSpecManager().get_kernel_spec("cpa").resource_dir
path = Path(directory) / "kernel.json"
data = json.loads(path.read_text())
data.setdefault("env", {}).update({
    "JAX_PLATFORMS": "cpu", "PYTHONNOUSERSITE": "1"
})
if "-s" not in data["argv"]:
    data["argv"].insert(1, "-s")
path.write_text(json.dumps(data, indent=2) + "\n")
print("Registered kernel:", path)
PY

# Preserve exact conda runtime builds as well as the hashed Python lock.
mamba list --explicit > conda-linux-64.explicit.txt
python -m pip freeze --all > installed-packages.txt
python verify_cpa.py --imports-only
echo "Installed. On your allocated GPU node, run: python verify_cpa.py --gpu"
