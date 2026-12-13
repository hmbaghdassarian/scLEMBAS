# Fresh CPA environment with GeomLoss

Linux x86_64, Python 3.10.16, NVIDIA RTX PRO 6000 Blackwell,
PyTorch 2.7.1 + CUDA 12.8, and GeomLoss 0.3.1.
The environment and notebook kernel are both named `cpa`.

The original CPA/PyTorch/scvi versions and all existing GPU lock entries are
preserved. GeomLoss is added as a hash-verified requirement. Conda creates only
the Python runtime; pip installs the entire pinned Python/CUDA application stack.

## Recreate the environment

Stop notebook kernels and jobs using the old `cpa` environment first. Your
saved models/data under `analysis/interim` and `analysis/processed` are outside
the environment and are not removed by these commands.

Unpack this revised archive into a clean directory. From a terminal:

```bash
cd cpa_clean_setup
mamba deactivate
mamba env remove -n cpa
mamba env create -f environment.yml
mamba activate cpa
bash install_cpa.sh
```

If no `cpa` environment exists, skip the deactivate/remove steps. The installer
does not remove an environment itself. It checks that you activated `cpa`, checks
the supplied file hashes, and rejects Conda-installed PyTorch/CUDA packages in
that environment to prevent the overlap that broke the previous installation.

On an allocated GPU node:

```bash
python verify_cpa.py --gpu
```

This checks CUDA forward/backward execution, EMD in feature/PLS space, H5AD
reading, a tiny no-validation CPA training run, and checkpoint save/load.
Select **Python (cpa)** in Jupyter and restart the kernel after installation.
There is no notebook rewrite required.

## Verify one of your existing models

The setup uses the same CPA commit, source metadata patch, torch/scvi versions,
and runtime helper as your original archive. Existing trained checkpoints can
be loaded without retraining. For example:

```bash
python verify_cpa.py --gpu \
  --saved-model /home/hmbaghda/orcd/pool/scLEMBAS/analysis/interim/cpa_models/trained_CPA_McCauley_fold0 \
  --adata /home/hmbaghda/orcd/pool/scLEMBAS/analysis/processed/McCauley_consensus_tf_activity.h5ad
```

This adds a read-only load/predict check on up to 32 cells from your dataset.
The preceding tiny training test uses temporary synthetic data and a temporary
checkpoint; your trained model is never retrained or overwritten.

## Pins and compatibility

| Component | Version |
|---|---|
| Python | 3.10.16 |
| torch / torchaudio | 2.7.1+cu128 |
| CUDA wheel libraries | Original pinned 12.8 stack |
| CPA source | `fbd7c0250edc23eff003a10c99655579c53afd63` |
| Local CPA version | 0.8.8+blackwell.1 |
| GeomLoss | 0.3.1 |
| scvi-tools | 0.20.3 |
| pytorch-lightning | 1.9.5 |
| torchmetrics | 0.11.4 |
| NumPy / SciPy | 1.26.4 / 1.12.0 |
| scikit-learn | 1.3.2 |
| AnnData | 0.9.2 |
| JAX / jaxlib | 0.4.23, CPU |

`requirements-cu128.lock` fixes every third-party Python version and hash,
including GeomLoss and the CUDA libraries. GeomLoss's NumPy/SciPy/torch
requirements are already satisfied by those pins. Its installation therefore
does not select another PyTorch or CUDA stack.

Keep Python application packages under this pip lock after creating the Conda
runtime. Adding GeomLoss or PyTorch later with another Conda solve can introduce
a second CUDA/PyTorch stack, which this fresh setup prevents.

Upstream CPA 0.8.8 declares torch/torchaudio <=2.0.1 and NumPy <1.24. The included
`patch_cpa_metadata.py` preserves the existing metadata-only compatibility
override for Blackwell: torch/torchaudio 2.7.1 and NumPy 1.26.4. CPA's model and
training source are unchanged. This remains a local compatibility build outside
upstream's declared version support.

## EMD in the notebook

Use the standalone EMD function from our conversation with:

```python
from geomloss import SamplesLoss
```

The checks use your Sinkhorn settings: `SamplesLoss('sinkhorn', p=2, blur=0.05)`.
They exercise feature and PLS coordinates. You do not need the broad
`scLEMBAS.metrics.distances` import for that standalone function. The old RMSE
compatibility shim, `kneed`, and `tqdm_joblib` are not needed by the EMD function.

The included GeomLoss checks use small point clouds and the tensorized backend.
GeomLoss's optional PyKeOps backend for very large point clouds is not included.

## Runtime helpers retained

```python
from cpa_runtime import read_tf_activity, load_trusted_cpa, DisableValidationCallbacks

tf_adata = read_tf_activity(file_name)
model = load_trusted_cpa(save_path, adata=tf_adata, use_gpu=True)
```

The H5AD helper handles newer serialized `None` metadata without modifying the
input file. Separately pickled embedding models still require versions compatible
with their creation environment. The environment preserves your original
scikit-learn/NumPy versions rather than upgrading them.

`load_trusted_cpa` temporarily enables legacy pickle loading for your own trusted
checkpoints, then restores the process setting. `DisableValidationCallbacks`
keeps final trained weights when validation is disabled. These helpers are
unchanged from your original archive.

The kernel launches with `-s`, `PYTHONNOUSERSITE=1`, `JAX_PLATFORMS=cpu`, and an
empty `LD_PRELOAD` to discard the temporary CUDA-library preload workaround.
PyTorch CUDA remains enabled.

## Reproducibility and verification

The installer keeps the original filenames and saves:

- `applied-cpa-metadata.patch`: exact metadata override.
- `built-wheels/`: the custom CPA and runtime helper wheels.
- `conda-linux-64.explicit.txt`: exact Conda runtime builds on your machine.
- `installed-packages.txt`: installed Python package inventory.

For subsequent reconstruction from your recorded Conda builds, replace the YAML
creation step with `mamba create -n cpa --file conda-linux-64.explicit.txt`, then
activate `cpa` and run the installer.

The host driver must support the RTX PRO 6000 and CUDA 12.8. The PyTorch wheel
requires glibc >=2.28. This setup installs neither the host driver nor an OS.
See `VALIDATION.md` for the checks actually run while preparing this revision.
