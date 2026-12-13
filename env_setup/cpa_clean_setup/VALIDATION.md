# Validation performed on 2026-12-13

## Passed in a fresh Python 3.10.16 environment

- Installed the original CPU comparison pins plus GeomLoss 0.3.1.
- Built CPA from the original pinned commit, applying only the original metadata patch.
- Built and installed the unchanged runtime helper.
- pip check: no broken requirements found.
- CPA, scvi, Scanpy, PyArrow, Matplotlib and GeomLoss imports.
- Sinkhorn EMD forward/backward on signed feature and PLS coordinates.
- H5AD null metadata compatibility.
- Two-epoch signed Gaussian CPA VAE training with no validation.
- Final trained weights differ from initial weights.
- Save/load reproduces every state-dictionary tensor.
- Temporary trusted-checkpoint setting is restored.
- Python 3.10 syntax and installer bash syntax.
- All 251 original GPU package pins retained; only geomloss==0.3.1 added.
- GPU lock dependency resolution dry run passed with hash requirements enabled.

## Must run on your cluster

No NVIDIA GPU or mamba executable is available on this validation host.
The local execution checks used torch/torchaudio 2.7.1+cpu; the supplied
GPU lock still uses the original 2.7.1+cu128 wheels and original NVIDIA pins.

Run python verify_cpa.py --gpu on your allocated GPU node after installing.
The optional --saved-model and --adata check is included, but your actual
trained checkpoints and dataset were not available for local testing.

The same local CPA metadata override remains outside upstream's declared
dependency support. Optional PyKeOps execution on large point clouds was
not tested or included; EMD checks use the tensorized backend.
