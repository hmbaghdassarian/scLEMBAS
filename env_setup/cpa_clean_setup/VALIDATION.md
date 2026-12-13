# Validation performed on 2026-12-11

## Checked configuration

- Linux x86_64, CPython 3.10.16.
- Exact GPU lock installed with hash verification.
- torch 2.7.1+cu128; torchaudio 2.7.1+cu128.
- CUDA build version reported as 12.8.
- Binary build flags reported:
  `sm_75 sm_80 sm_86 sm_90 sm_100 sm_120 compute_120`.
- CPA source revision:
  `fbd7c0250edc23eff003a10c99655579c53afd63`.
- Only CPA dependency metadata and its local version label were changed.
- The local helper package was installed and exercised.

## Passed

- Import CPA directly in a fresh process, without importing Matplotlib first.
- Import scvi, Scanpy, Matplotlib, Ray, PyArrow, JAX and the pinned stack.
- Verify Matplotlib's data directory and PyArrow.PyExtensionType.
- `python -m pip check`: `No broken requirements found.`
- `uv pip check`: all installed package requirements compatible.
- Read an H5AD containing a manually reproduced null-encoded mask_var field,
  reconstruct None, and confirm its activity matrix is unchanged.
- Train a Gaussian, variational CPA on signed inputs for two epochs.
- Use 72 training cells and 24 held-out cells, with zero validation cells.
- Apply the no-validation callback removal.
- Confirm final model state differs from initialization.
- Confirm finite reconstruction losses.
- Save and reload the test model and compare every state-dictionary tensor.
- Confirm the temporary checkpoint-loading setting is restored afterward.
- Parse setup/support/verification Python sources using Python 3.10 syntax.
- Check installer shell syntax with `bash -n`.
- Build the custom CPA and runtime helper wheels with pip's build frontend.

An initial check using torch/torchaudio 2.7.1+cpu also passed training and
save/load. All non-GPU package versions in that comparison lock match the
CUDA lock. The CUDA lock adds the NVIDIA libraries and Triton, and replaces
the two CPU wheels with the CUDA 12.8 wheels.

## Not tested here

- NVIDIA GPU execution: no NVIDIA GPU or driver was available on this host.
  Binary architecture flags are evidence of compiled support, not execution.
  Run `python verify_cpa.py --gpu` on your allocated Blackwell node.
- Mamba environment creation: this host had no mamba executable. The Python
  package checks used a fresh Python 3.10.16 virtual environment. The supplied
  mamba YAML pins the runtime packages; the installer exports the exact conda
  runtime build URLs selected on your cluster for subsequent reconstruction.
- Your full McCauley dataset, full training schedule, or separately pickled
  embedding models from another environment.

This validation does not make the locally adjusted CPA version an upstream-
supported release. The package metadata override is explicit and recorded.
