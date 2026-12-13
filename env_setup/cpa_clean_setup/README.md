# Fresh CPA environment for a Blackwell GPU

Target: Linux x86_64, Python 3.10.16, NVIDIA RTX PRO 6000 Blackwell
(compute capability 12.0), PyTorch 2.7.1 + CUDA 12.8. The NVIDIA driver
must support this GPU and CUDA runtime. The PyTorch wheel requires glibc
2.28 or newer. This does not install a driver.

## Create and install

After removing your old environment, unpack this directory and run:

```bash
cd cpa_clean_setup
mamba env create -f environment.yml
mamba activate cpa
bash install_cpa.sh
```

The script does not clone or delete an existing conda environment. It installs
Python packages into the new `cpa` environment, builds two small local wheels,
checks dependencies, and registers the notebook kernel `Python (cpa)`.
Select that kernel and restart it before using the new environment.

On an allocated GPU node, from this directory:

```bash
python verify_cpa.py --gpu
```

This checks actual CUDA forward/backward execution, then trains a tiny
Gaussian CPA VAE on signed inputs for two epochs without validation. It also
checks null metadata in H5AD files, final-weight retention, and checkpoint
save/load. Run without `--gpu` to run the training checks on CPU.

## Source and reproducibility

CPA comes from your original repository, not a different implementation:

https://github.com/theislab/cpa

Pinned commit: `fbd7c0250edc23eff003a10c99655579c53afd63`.

Upstream version 0.8.8 requires torch <=2.0.1, torchaudio <=2.0.1 and numpy
<1.24. That PyTorch generation does not support this Blackwell GPU. The
installer checks out the pinned commit and applies the recorded,
metadata-only changes in `patch_cpa_metadata.py`:

| Metadata | Local build |
|---|---|
| CPA version | 0.8.8+blackwell.1 |
| torch | 2.7.1 |
| torchaudio | 2.7.1 |
| numpy | 1.26.4 |

No CPA Python model or training source is changed. This is a local
compatibility build outside upstream's declared dependency support. Ordinary
`pip install git+https://github.com/theislab/cpa` would reintroduce the old
limits; use the supplied installer for this configuration.

`requirements-cu128.lock` fixes every third-party Python package version and
SHA256 hashes, including CUDA libraries. Pip validates the hashes during
installation. `requirements.in` records the principal compatibility choices;
it is documentation for the lock, not a replacement for installing it.
`requirements-cpu-tested.txt` records the comparison stack used for the
initial CPU check. GPU and CPU locks differ only in torch/torchaudio builds
and GPU-only libraries.

The installer saves:

- `applied-cpa-metadata.patch`: exact metadata override.
- `built-wheels/`: the custom CPA and runtime helper wheels.
- `conda-linux-64.explicit.txt`: exact conda runtime builds selected on your
  machine, including Python and its compiled dependencies.
- `installed-packages.txt`: an installed-package inventory.

Keep these with the supplied lock. To recreate those exact conda runtime
builds later, replace the YAML creation step with:

```bash
mamba create -n cpa --file conda-linux-64.explicit.txt
```

Then activate and run `install_cpa.sh` as above. This fully pins the Python
package stack from the outset and records the first conda solve for exact
future conda reconstruction. No GPU driver or operating-system lock is
implied. Installation is specific to Linux x86_64 and Python 3.10.

## Compatibility choices

| Package | Pin | Purpose |
|---|---|---|
| Python | 3.10.16 | Within CPA's Python range; Blackwell wheel available |
| torch / torchaudio | 2.7.1+cu128 | Blackwell-capable CUDA build |
| scvi-tools | 0.20.3 | Preserve the API CPA imports |
| pytorch-lightning | 1.9.5 | Preserve CPA's training hooks |
| torchmetrics | 0.11.4 | Compatible metrics API without newer optional import chains |
| numpy | 1.26.4 | Avoid NumPy 2 ABI changes; newer RandomState pickle constructor |
| scipy | 1.12.0 | Within CPA's declared range |
| matplotlib | 3.8.4 | Fixed, clean installation |
| anndata | 0.9.2 | Preserve compatibility with old scvi |
| ray / pyarrow | 2.9.3 / 20.0.0 | Keep PyExtensionType available |
| jax / jaxlib | 0.4.23 | Preserve old scvi/Flax compatibility; JAX runs on CPU |

Flax, Optax, Chex, Orbax, Numba and the remaining indirect dependencies are
also locked. Only mamba creates the Python runtime; pip installs the entire
Python application stack consistently afterward. Avoid a later general
`mamba update` or unpinned `pip install -U` if you want to retain this stack.

The kernelspec sets `JAX_PLATFORMS=cpu` and `PYTHONNOUSERSITE=1` and launches
Python with `-s`. This prevents unrelated user-installed packages from
entering this kernel. JAX's CPU setting does not disable PyTorch CUDA.

## Read your TF activity H5AD

The new environment cannot make an old AnnData reader understand a newly
serialized `None` without an explicit compatibility handler. This included
helper registers that handler and leaves the file unchanged:

```python
from cpa_runtime import read_tf_activity
tf_adata = read_tf_activity(file_name)
```

It reads `.X`, `.obs`, `.var`, `.obsm`, and H5AD metadata. It does not load
the separately pickled PCA/UMAP/PLS models. The particular RandomState
constructor error should be addressed by the newer NumPy, but arbitrary
scikit-learn/UMAP pickles still require matching their creation environment.
Do not assume those older models are made portable by rebuilding CPA.

If retaining your own H5AD reader, call `enable_null_reader()` from
`cpa_runtime` before `sc.read_h5ad`; your reader's later pickle-loading loop
is a separate compatibility question.

## Train without validation

Use your existing barcode mapping with `valid_split=[]`. Then:

```python
from cpa_runtime import DisableValidationCallbacks

model.train(
    max_epochs=20,
    use_gpu=True,
    batch_size=batch_size,
    plan_kwargs=trainer_params,
    callbacks=[DisableValidationCallbacks()],
    limit_val_batches=0,
    num_sanity_val_steps=0,
    enable_checkpointing=False,
    save_path=save_path,
)
```

CPA otherwise adds validation callbacks automatically. The older scvi
SaveBestState callback initializes its saved state before training and can
restore those initial weights when validation never runs. The helper removes
that callback and early stopping at fit start; it keeps final trained weights.

## Reload your own saved CPA model

PyTorch 2.6+ changed torch.load's default to weights_only=True. Old scvi
checkpoints include more than weights. For your own trusted checkpoints:

```python
from cpa_runtime import load_trusted_cpa
model = load_trusted_cpa(save_path, adata=tf_adata, use_gpu=True)
```

This temporarily selects the legacy pickle-loading behavior for that call,
then restores the process setting. It is not appropriate for untrusted
checkpoints or concurrent unrelated checkpoint loads. It does not modify
CPA/scvi source or enable a permanent global load override.

## Validation scope

See `VALIDATION.md` for the checks actually run while preparing this setup.
The setup's CPU tests are not evidence of GPU execution. Your successful
`python verify_cpa.py --gpu` run is the required Blackwell confirmation.

## Primary references

- [Pinned CPA source and upstream requirements](https://github.com/theislab/cpa/blob/fbd7c0250edc23eff003a10c99655579c53afd63/pyproject.toml)
- [Official PyTorch installation versions](https://pytorch.org/get-started/previous-versions/)
- [Blackwell support in PyTorch 2.7](https://pytorch.org/blog/pytorch-2-7/)
- [PyArrow 21 removal of PyExtensionType](https://arrow.apache.org/blog/2025/07/17/21.0.0-release/)
- [AnnData serialization changes](https://anndata.readthedocs.io/en/stable/release-notes/index.html)
- [PyTorch checkpoint-loading defaults](https://docs.pytorch.org/docs/stable/notes/serialization.html)
