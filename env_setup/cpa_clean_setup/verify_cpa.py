"""Check imports, EMD, H5AD, training, final weights, and checkpoint reload."""
import argparse
import importlib.metadata as metadata
import os
from pathlib import Path
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", action="store_true", help="Require GPU execution")
parser.add_argument("--imports-only", action="store_true")
parser.add_argument("--saved-model", type=Path, help="Optionally load your own existing CPA model")
parser.add_argument("--adata", type=Path, help="Original TF activity H5AD for --saved-model")
args = parser.parse_args()
if bool(args.saved_model) != bool(args.adata):
    parser.error("Use --saved-model and --adata together.")

import cpa
import h5py
import matplotlib
import numpy as np
import pandas as pd
import pyarrow
import ray
import scanpy
import torch
from anndata import AnnData
from geomloss import SamplesLoss
from sklearn.cross_decomposition import PLSRegression
from cpa_runtime import (
    DisableValidationCallbacks, load_trusted_cpa, read_tf_activity,
)

for name in ["cpa-tools", "torch", "scvi-tools", "pytorch-lightning",
             "torchmetrics", "numpy", "anndata", "matplotlib", "pyarrow", "geomloss"]:
    print(name, metadata.version(name), flush=True)
assert metadata.version("cpa-tools") == "0.8.8+blackwell.1"
assert metadata.version("torch").split("+")[0] == "2.7.1"
assert metadata.version("torch") == torch.__version__, "Torch metadata/runtime mismatch"
assert metadata.version("geomloss") == "0.3.1"
assert metadata.version("numpy") == "1.26.4"
assert hasattr(pyarrow, "PyExtensionType")
assert Path(matplotlib.get_data_path()).is_dir()
print("IMPORT CHECK PASSED", flush=True)
if args.imports_only:
    raise SystemExit(0)

torch.set_num_threads(2)
device = "cpu"
if args.gpu:
    assert torch.cuda.is_available(), "No allocated CUDA device is available"
    assert torch.version.cuda == "12.8", torch.version.cuda
    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Capability:", torch.cuda.get_device_capability(0), flush=True)
    print("Architectures:", torch.cuda.get_arch_list(), flush=True)
    x = torch.randn(128, 128, device=device, requires_grad=True)
    (x @ x.T).square().mean().backward()
    torch.cuda.synchronize()
    print("GPU FORWARD/BACKWARD PASSED", flush=True)

# Same Sinkhorn settings as the scLEMBAS/CPA comparison; no scLEMBAS imports.
emd_rng = np.random.default_rng(888)
features = emd_rng.normal(size=(24, 6)).astype("float32")
targets = np.eye(3)[np.arange(24) % 3]
pls_model = PLSRegression(n_components=2).fit(features, targets)
loss_fn = SamplesLoss("sinkhorn", p=2, blur=0.05).to(device)
for name, values in [("feature", features), ("PLS", pls_model.transform(features))]:
    points = torch.tensor(values, device=device, requires_grad=True)
    shifted = points.detach() + 0.3
    identical = loss_fn(points, points)
    separated = loss_fn(points, shifted)
    assert torch.isfinite(identical) and torch.isfinite(separated)
    assert abs(identical.item()) < 1e-5
    assert separated.item() > 0
    separated.backward()
    assert points.grad is not None and torch.isfinite(points.grad).all()
    print(f"EMD {name.upper()} FORWARD/BACKWARD PASSED ({device})", flush=True)

rng = np.random.default_rng(888)
adata = AnnData(rng.normal(size=(96, 12)).astype("float32"))
adata.obs["condition"] = ["ctrl", "pertA", "pertB"] * 32
adata.obs["cell_type"] = ["A", "B"] * 48
adata.obs["split_B"] = ["train"] * 72 + ["test"] * 24

with tempfile.TemporaryDirectory(prefix="cpa-check-") as directory:
    h5ad = Path(directory) / "tf_activity.h5ad"
    adata.uns["pca"] = {"params": {"test_value": 1}}
    adata.write_h5ad(h5ad)
    # Reproduce the null entry written by newer AnnData versions.
    with h5py.File(h5ad, "r+") as handle:
        elem = handle["uns/pca/params"].create_dataset(
            "mask_var", data=h5py.Empty("float32")
        )
        elem.attrs["encoding-type"] = "null"
        elem.attrs["encoding-version"] = "0.1.0"
    read_back = read_tf_activity(h5ad)
    assert read_back.uns["pca"]["params"]["mask_var"] is None
    assert np.array_equal(read_back.X, adata.X)
    print("H5AD NULL COMPATIBILITY PASSED", flush=True)

    cpa.CPA.setup_anndata(
        adata, perturbation_key="condition", control_group="ctrl",
        categorical_covariate_keys=["cell_type"], is_count_data=False,
        max_comb_len=1,
    )
    model = cpa.CPA(
        adata, split_key="split_B", train_split="train", valid_split=[],
        test_split="test", n_latent=8, recon_loss="gauss", doser_type="linear",
        n_hidden_encoder=16, n_layers_encoder=2,
        n_hidden_decoder=16, n_layers_decoder=2,
        variational=True, seed=888,
    )
    before = {k: v.detach().clone() for k, v in model.module.state_dict().items()}
    model.train(
        max_epochs=2, use_gpu=args.gpu, batch_size=24,
        plan_kwargs={
            "n_epochs_pretrain_ae": None, "n_epochs_adv_warmup": None,
            "n_epochs_kl_warmup": None, "adv_steps": None,
            "n_hidden_adv": 8, "n_layers_adv": 2,
            "do_clip_grad": True, "gradient_clip_value": 1.0,
            "step_size_lr": 10,
        },
        callbacks=[DisableValidationCallbacks()],
        limit_val_batches=0, num_sanity_val_steps=0,
        enable_checkpointing=False, enable_progress_bar=False,
        logger=False, save_path=False,
    )
    assert len(model.valid_indices) == 0
    assert len(model.train_indices) == 72 and len(model.test_indices) == 24
    assert any(not torch.equal(before[k].cpu(), v.cpu())
               for k, v in model.module.state_dict().items())
    assert np.isfinite(model.epoch_history["recon_loss"]).all()
    print("SIGNED GAUSSIAN VAE / NO-VALIDATION TRAINING PASSED", flush=True)

    save_path = Path(directory) / "saved_model"
    model.save(str(save_path), overwrite=True, save_anndata=False)
    loaded = load_trusted_cpa(str(save_path), adata=adata, use_gpu=args.gpu)
    for key, value in model.module.state_dict().items():
        assert torch.equal(value.cpu(), loaded.module.state_dict()[key].cpu()), key
    assert os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") is None
    print("TRUSTED CHECKPOINT SAVE/LOAD PASSED", flush=True)

if args.saved_model:
    saved_adata = read_tf_activity(args.adata)
    saved_model = load_trusted_cpa(str(args.saved_model), adata=saved_adata, use_gpu=args.gpu)
    assert saved_model.is_trained_, "Checkpoint is not marked trained"
    query = saved_adata[:min(32, saved_adata.n_obs)].copy()
    saved_model.predict(query, batch_size=32, n_samples=1)
    predicted = query.obsm["CPA_pred"]
    assert predicted.shape == query.shape and np.isfinite(predicted).all()
    print("EXISTING CPA MODEL LOAD/PREDICT PASSED:", args.saved_model, flush=True)

print("ALL REQUESTED CHECKS PASSED", flush=True)
