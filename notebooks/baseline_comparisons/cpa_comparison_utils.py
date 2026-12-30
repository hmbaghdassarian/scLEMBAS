"""Exploratory condition-level CPA comparisons. Existing analysis code is read only.

Heavy dependencies are imported only by the entry points that need them. The
metric kernels and paired statistics can be checked independently of CPA/scvi.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import gc
import hashlib
import json
import os
import pickle
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse, stats

SCHEMA = "cpa_condition_exploration_v1"
METRICS = ("Cosine residual", "EMD", "Rank")
FEATURE_MODES = ("Global", "Weighted", "DE-filtered")
REFERENCE_GROUPINGS = ("perturbation", "condition")
FULL_SPACE = "Full TF space"
DATASETS = {
    "McCauley": dict(cat_col="cell_type", pert_col="ligand",
                     tf_file="McCauley_consensus_tf_activity.h5ad"),
    "Kang": dict(cat_col="seurat_annotations", pert_col="stim",
                 tf_file="Kang_tf_activity.h5ad"),
}


@dataclass(frozen=True)
class Settings:
    seed: int = 888
    n_samples: int = 1  # Same single latent draw as the supplied CPA notebooks.
    batch_size: int = 2048
    de_alpha: float = 0.05
    de_effect_size: float = 0.15
    de_fraction: float = 0.20
    de_min_features: int = 10
    fdr_alpha: float = 0.10
    test_type: str = "one-sided"
    # Same family as the current baseline comparisons: baselines within a
    # dataset/grouping/metric. With CPA alone this is a one-test family (q=p).
    fdr_scope: str = "within_metric"
    rank_candidates: str = "all_heldout_conditions"
    include_reduced: bool = True
    device: str = "auto"
    sinkhorn_backend: str = "auto"

    def __post_init__(self):
        if self.n_samples != 1:
            raise ValueError("Keep n_samples=1 for the supplied single-draw prediction convention.")
        if self.test_type not in {"one-sided", "two-sided"}:
            raise ValueError("Unknown test_type")
        if self.fdr_scope not in {"within_metric", "dataset_space"}:
            raise ValueError("Unknown fdr_scope")
        if self.rank_candidates != "all_heldout_conditions":
            raise ValueError("This explorer uses the random-baseline rank rule over held-out condition labels.")
        if not (0 < self.de_fraction <= 1 and 0 < self.fdr_alpha < 1):
            raise ValueError("Invalid DE fraction or FDR threshold")


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def file_fingerprint(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return dict(path=str(path.resolve()), size=path.stat().st_size, sha256=h.hexdigest())


def read_adata(path):
    import anndata as ad
    import h5py
    from anndata._io.specs.registry import IOSpec, _REGISTRY

    @_REGISTRY.register_read(h5py.Dataset, IOSpec("null", "0.1.0"))
    def read_null(elem, *, _reader):
        return None

    return ad.read_h5ad(path)


def read_dataset(data_path, author):
    cfg = DATASETS[author]
    data = read_adata(Path(data_path) / "processed" / cfg["tf_file"])
    if not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError("Cell barcodes and TF names must be unique")
    condition = data.obs[cfg["cat_col"]].astype(str) + "^" + data.obs[cfg["pert_col"]].astype(str)
    if "condition" in data.obs and not data.obs.condition.astype(str).equals(condition):
        raise ValueError("Stored condition labels differ from cell type / perturbation labels")
    data.obs["condition"] = condition
    return data[:, sorted(data.var_names)].copy()


def validate_split(data, split, author):
    """Prove the complement-style CPA labels equal the explicit scLEMBAS split."""
    train = pd.Index(split["train_barcodes"])
    test = pd.Index(split["test_barcodes"])
    if not train.is_unique or not test.is_unique or len(train.intersection(test)):
        raise ValueError("Duplicate or overlapping training/test barcodes")
    if set(train) | set(test) != set(data.obs_names):
        raise ValueError("Splits must partition exactly the cells in the TF input file")
    labels = data.obs.condition.astype(str)
    if set(labels.loc[train]) != set(split["train_conds"]):
        raise ValueError("train_barcodes / train_conds mismatch")
    if set(labels.loc[test]) != set(split["test_conds"]):
        raise ValueError("test_barcodes / test_conds mismatch")
    if set(split["train_conds"]) & set(split["test_conds"]):
        raise ValueError("Training and held-out conditions overlap")
    cfg = DATASETS[author]
    for col in (cfg["cat_col"], cfg["pert_col"]):
        if not set(data.obs.loc[test, col].astype(str)).issubset(set(data.obs.loc[train, col].astype(str))):
            raise ValueError("A held-out component is unseen in training")
    if author == "Kang" and set(data.obs[cfg["pert_col"]].astype(str)) != {"CTRL", "STIM"}:
        raise ValueError("Expected the Kang CTRL/STIM arms")
    return dict(n_train=len(train), n_test=len(test), n_test_conditions=len(split["test_conds"]))


def read_splits(data_path, data, author):
    path = Path(data_path) / "processed" / f"{author}_5foldCV_splits.json"
    splits = json.loads(path.read_text())
    if set(splits) != {str(i) for i in range(5)}:
        raise ValueError("Expected folds 0–4")
    for split in splits.values():
        validate_split(data, split, author)
    heldout = [c for s in splits.values() for c in s["test_conds"]]
    if len(heldout) != len(set(heldout)):
        raise ValueError("A condition is held out in multiple folds; do not count it as independent pairs")
    expected = set(data.obs.condition.astype(str))
    if author == "McCauley":
        expected = {c for c in expected if c.split("^", 1)[1] != "CTRL"}
    if set(heldout) != expected:
        raise ValueError("The five held-out folds do not cover the expected target conditions")
    return splits


def source_condition(condition, author):
    cell_type, perturbation = str(condition).split("^", 1)
    if author == "Kang":
        source = {"CTRL": "STIM", "STIM": "CTRL"}[perturbation]
    else:
        if perturbation == "CTRL":
            raise ValueError("McCauley targets must be non-control")
        source = "CTRL"
    return f"{cell_type}^{source}"


def expected_prediction_obs(data, split, author):
    cfg = DATASETS[author]
    train = data.obs.loc[split["train_barcodes"]]
    rows = []
    for condition in sorted(split["test_conds"]):
        cell_type, perturbation = condition.split("^", 1)
        source = source_condition(condition, author)
        sources = train.index[train.condition.astype(str).eq(source)].tolist()
        if not sources:
            raise ValueError(f"No training source cells for {condition}")
        for barcode in sources:
            rows.append({cfg["cat_col"]: cell_type, cfg["pert_col"]: perturbation,
                         "condition": condition, "counterfactual_condition": source,
                         "vae_input_barcodes": barcode})
    return pd.DataFrame(rows)


def restore_source_metadata(prediction, data, split, author):
    """Recover metadata only from the original, validated <row>_predicted IDs."""
    expected = expected_prediction_obs(data, split, author)
    columns = list(expected)
    missing = [c for c in columns if c not in prediction.obs or prediction.obs[c].isna().any()]
    if missing:
        row_ids = prediction.obs_names.str.extract(r"^(\d+)_predicted$", expand=False)
        if row_ids.isna().any():
            raise ValueError("Cannot infer missing metadata from these prediction row IDs")
        row_ids = row_ids.astype(int).to_numpy()
        if not np.array_equal(np.sort(row_ids), np.arange(len(expected))):
            raise ValueError("Prediction row IDs/counts differ from original source-cell construction")
        reconstructed = expected.iloc[row_ids].set_axis(prediction.obs_names)
        for col in columns:
            if col in prediction.obs:
                known = prediction.obs[col].notna()
                if not prediction.obs.loc[known, col].astype(str).equals(reconstructed.loc[known, col].astype(str)):
                    raise ValueError(f"Saved / reconstructed {col} mismatch")
            prediction.obs[col] = reconstructed[col].to_numpy()
        prediction.uns["source_barcode_alignment"] = "reconstructed from validated original row IDs"
    key_cols = ["condition", "vae_input_barcodes"]
    expected_idx = pd.MultiIndex.from_frame(expected[key_cols].astype(str))
    actual_idx = pd.MultiIndex.from_frame(prediction.obs[key_cols].astype(str))
    if not actual_idx.is_unique or set(actual_idx) != set(expected_idx):
        raise ValueError("Prediction source/target pairs differ from the explicit fold")
    positions = expected_idx.get_indexer(actual_idx)
    pd.testing.assert_frame_equal(
        prediction.obs[columns].astype(str).reset_index(drop=True),
        expected.iloc[positions][columns].astype(str).reset_index(drop=True),
    )
    return prediction


def align_prediction(prediction, reference, data, split, author):
    """Validate independently supplied labels before reordering cells or features."""
    import anndata as ad
    prediction = restore_source_metadata(prediction.copy(), data, split, author)
    reference = restore_source_metadata(reference, data, split, author)
    key_cols = ["condition", "vae_input_barcodes"]
    pkeys = pd.MultiIndex.from_frame(prediction.obs[key_cols].astype(str))
    rkeys = pd.MultiIndex.from_frame(reference.obs[key_cols].astype(str))
    positions = pkeys.get_indexer(rkeys)
    if len(pkeys) != len(rkeys) or (positions < 0).any():
        raise ValueError("CPA / scLEMBAS counterfactual pairs mismatch")
    if not prediction.var_names.is_unique or set(prediction.var_names) != set(reference.var_names):
        raise ValueError("CPA / scLEMBAS TF features mismatch")
    X = dense(prediction[positions, reference.var_names].X)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite predictions")
    aligned = ad.AnnData(X=X, obs=reference.obs.copy(), var=reference.var.copy())
    aligned.uns.update(prediction.uns)
    return aligned


def load_sclembas_fold(merged, data, split, fold, author):
    import anndata as ad
    saved = merged[f"none_{fold}"]
    # Match 01C's cross-version pickle handling before any AnnData slicing.
    # Older anndata can unpickle aligned mappings as plain dicts without _view.
    saved = ad.AnnData(X=saved.X.copy(), obs=saved.obs.copy(), var=saved.var.copy())
    if not saved.var_names.is_unique or set(saved.var_names) != set(data.var_names):
        raise ValueError("Saved scLEMBAS / observed TF feature mismatch")
    target = saved.obs.condition.astype(str).isin(split["test_conds"])
    test = saved[target, data.var_names]
    if not test.obs.batch.isin(["actual", "predicted"]).all():
        raise ValueError("Unexpected batches in held-out scLEMBAS predictions")
    actual = test[test.obs.batch.eq("actual")]
    predicted = test[test.obs.batch.eq("predicted")]
    actual = ad.AnnData(X=actual.X.copy(), obs=actual.obs.copy(), var=actual.var.copy())
    predicted = ad.AnnData(X=predicted.X.copy(), obs=predicted.obs.copy(), var=predicted.var.copy())
    if not actual.obs_names.is_unique or set(actual.obs_names) != set(split["test_barcodes"]):
        raise ValueError("Saved actual cells do not equal this fold's held-out barcodes")
    np.testing.assert_allclose(dense(actual.X), dense(data[actual.obs_names].X), rtol=1e-5, atol=1e-6,
                               err_msg="Saved actual TF values differ from the current input file")
    restore_source_metadata(predicted, data, split, author)
    if not np.isfinite(dense(predicted.X)).all():
        raise ValueError("Non-finite scLEMBAS predictions")
    return actual, predicted


def make_counterfactual_input(model_data, split, author):
    import anndata as ad
    expected = expected_prediction_obs(model_data, split, author)
    targets = []
    for condition in expected.condition:
        targets.append(model_data.obs_names[model_data.obs.condition.astype(str).eq(condition)][0])
    source_pos = model_data.obs_names.get_indexer(expected.vae_input_barcodes)
    target_pos = model_data.obs_names.get_indexer(targets)
    obs = model_data.obs.iloc[target_pos].copy()
    obs.index = pd.Index([f"cf_{i}" for i in range(len(obs))])
    for col in expected:
        obs[col] = expected[col].to_numpy()
    obs["split"] = "test"
    cf = ad.AnnData(X=model_data.X[source_pos].copy(), obs=obs, var=model_data.var.copy())
    for key, values in model_data.obsm.items():
        if isinstance(values, pd.DataFrame):
            values = values.iloc[target_pos].copy().set_axis(cf.obs_names)
        else:
            values = values[target_pos].copy()
        cf.obsm[key] = values
    np.testing.assert_array_equal(dense(cf.X), dense(model_data.X[source_pos]))
    return cf


def generate_cpa_prediction(data_path, data, split, fold, author, reference, settings):
    import cpa
    import torch
    model_dir = Path(data_path) / "interim" / "cpa_models" / f"trained_CPA_{author}_fold{fold}"
    checkpoint_path = model_dir / "model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    names = pd.Index(checkpoint["var_names"])
    if not names.is_unique or set(names) != set(data.var_names):
        raise ValueError("Checkpoint / input TF feature mismatch")
    model_data = data[:, names].copy()
    model_data.obs["split"] = "train"
    model_data.obs.loc[split["test_barcodes"], "split"] = "test"
    # CPA.load restores saved encoders and re-runs setup_anndata with its saved
    # arguments. This avoids stale class-level encoders when using both datasets.
    use_gpu = settings.device != "cpu" and torch.cuda.is_available()
    with patch.dict(os.environ, {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}):
        model = cpa.CPA.load(str(model_dir), adata=model_data, use_gpu=use_gpu)
    if model.module.recon_loss != "gauss":
        raise ValueError("Expected signed Gaussian CPA reconstruction")
    if set(model_data.obs_names[model.train_indices]) != set(split["train_barcodes"]):
        raise ValueError("Restored CPA training indices differ from the requested fold")
    cf = make_counterfactual_input(model_data, split, author)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)
    model.module.eval()
    model.predict(cf, batch_size=settings.batch_size, n_samples=1, return_mean=True)
    cf.X = np.asarray(cf.obsm["CPA_pred"])
    predicted = align_prediction(cf, reference, data, split, author)
    predicted.uns["cpa_exploration_provenance"] = {
        "schema": SCHEMA, "dataset": author, "fold": fold, "seed": settings.seed,
        "n_samples": 1, "checkpoint_sha256": file_fingerprint(checkpoint_path)["sha256"],
    }
    del model, model_data, cf, checkpoint
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predicted


def load_condition_selectors(data_path, author, data, settings, splits, reference_grouping, output_dir):
    """Apply either selected pair to CONDITION targets, never perturbation DE pools.

    Reuse valid current-run condition DE rows. If the alternative contrast was
    not calculated for condition targets, calculate those rows only and save
    them in the exploration directory. Canonical DE files are never replaced.
    """
    from pseudobulk_utils import (load_reference_protocol, read_reference_rankings,
                                 get_de_path, reference_mask, REFERENCE_SCHEMA)
    from scLEMBAS.metrics.differential_expression import get_de, get_weighting
    delta, contrasts = load_reference_protocol(data_path=data_path)
    rankings = read_reference_rankings(data_path=data_path)
    delta_code, contrast = delta[reference_grouping], contrasts[reference_grouping]
    run_id = str(rankings.run_id.iloc[0])
    path = Path(get_de_path(data_path, author, contrast))
    table = pd.read_csv(path, dtype={"group": str, "features": str}) if path.is_file() else pd.DataFrame()
    if not table.empty:
        requirements = dict(reference_schema=REFERENCE_SCHEMA, reference_scope="datasetwide",
                            profile_aggregation="pooled_cells_before_metric", drf_run_id=run_id,
                            de_contrast=contrast)
        for col, expected in requirements.items():
            if col not in table or not table[col].astype(str).eq(expected).all():
                raise ValueError(f"Stale / incompatible DE file: {path} ({col}); rerun native DE first")
        if "scoring_unit" not in table or not table.scoring_unit.eq(table["groupby"]).all():
            raise ValueError(f"DE grouping provenance mismatch: {path}")
        table = table.loc[table["groupby"].eq("condition")].copy()
    features = data.var_names
    cfg = DATASETS[author]
    selectors, de_rows = {}, []
    for fold, split in splits.items():
        for condition in split["test_conds"]:
            target = data.obs.condition.astype(str).eq(condition)
            delta_mask = reference_mask(data.obs, condition, delta_code, author,
                                        cfg["cat_col"], cfg["pert_col"], "CTRL")
            de_mask = reference_mask(data.obs, condition, contrast, author,
                                     cfg["cat_col"], cfg["pert_col"], "CTRL")
            if not delta_mask.any() or not de_mask.any():
                raise ValueError(f"Unavailable selected reference for {author}, {condition}")
            de = (table.loc[table.fold.eq(int(fold)) & table.group.eq(condition)].copy()
                  if not table.empty else pd.DataFrame())
            if de.empty:
                de = get_de(dense(data[target].X).astype(float), dense(data[de_mask].X).astype(float),
                            features, settings.de_alpha, "effect_size")
                de["rank"] = np.arange(1, len(de) + 1)
                de["weight"] = get_weighting(de.cliffs_delta)
                de["de_source"] = "Computed in exploration for a condition target"
            else:
                de["de_source"] = "Current canonical condition DE"
                if "n_test" not in de or not de.n_test.eq(int(target.sum())).all():
                    raise ValueError("Canonical DE target-cell counts differ from current observed data")
                if "n_reference" not in de or not de.n_reference.eq(int(de_mask.sum())).all():
                    raise ValueError("Canonical DE reference-cell counts differ from current observed data")
            if len(de) != len(features) or not de.features.is_unique or set(de.features) != set(features):
                raise ValueError("Condition DE must contain every TF feature exactly once")
            weights = de.set_index("features").loc[features, "weight"].to_numpy(dtype=float)
            if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
                raise ValueError("Malformed condition feature weights")
            expected_weights = pd.Series(get_weighting(de.cliffs_delta), index=de.features).loc[features].to_numpy()
            if not np.allclose(weights, expected_weights, rtol=1e-10, atol=1e-12):
                raise ValueError("Canonical weights do not match the full-feature continuous weighting rule")
            # Same rank, effect, FDR and total-feature cap as load_de_features.
            ordered = de.assign(abs_effect=de.cliffs_delta.abs()).sort_values(
                ["abs_effect", "rank"], ascending=[False, True])
            eligible = ordered.MWU_fdr.le(settings.de_alpha) & ordered.abs_effect.ge(settings.de_effect_size)
            chosen = ordered.loc[eligible, "features"].iloc[:int(np.floor(settings.de_fraction * len(features)))]
            mask = features.isin(chosen) if len(chosen) >= settings.de_min_features else None
            de["selected_for_DE_scoring"] = de.features.isin(chosen) if mask is not None else False
            selectors[(int(fold), condition)] = dict(
                weights=weights, mask=mask,
                delta_mean=dense(data[delta_mask].X).astype(float).mean(axis=0),
            )
            de_rows.append(de.assign(fold=int(fold), group=condition, groupby="condition",
                reference_grouping=reference_grouping, delta_reference=delta_code,
                de_contrast=contrast, drf_run_id=run_id, n_delta_reference=int(delta_mask.sum()),
                n_test=int(target.sum()), n_reference=int(de_mask.sum())))
    pd.concat(de_rows, ignore_index=True).to_csv(
        Path(output_dir) / f"{author}_{reference_grouping}_condition_DE.csv", index=False)
    return selectors, dict(dataset=author, reference_grouping=reference_grouping, delta_reference=delta_code,
                           de_contrast=contrast, drf_run_id=run_id,
                           reference_pair=f"{delta_code}/{contrast}")


def weighted_cosine(u, v, weights=None):
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        u, v = u * np.sqrt(w), v * np.sqrt(w)
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if not np.isfinite(denom) or denom == 0:
        return np.nan
    return float(np.clip(1 - np.dot(u, v) / denom, 0, 2))


def cosine_residual(observed_mean, predicted_mean, control_mean, test_mean, weights=None):
    axis = test_mean - control_mean
    a = weighted_cosine(observed_mean - control_mean, axis, weights)
    b = weighted_cosine(predicted_mean - control_mean, axis, weights)
    return abs(a - b)


def rank_one_condition(observed_mean, predicted_means, self_index, weights=None):
    """Exact <=-tie Manhattan rank rule from distances.rank_score, per query.

    For a weighted query, apply THAT query's weights to every candidate. A
    candidate's own DE mask/weights must never set its distance to another query.
    """
    candidates = np.asarray(predicted_means)
    if len(candidates) < 2:
        return np.nan
    error = np.abs(candidates - observed_mean)
    if weights is not None:
        error = error * (error.shape[1] * np.asarray(weights))
    distances = error.sum(axis=1)
    other = np.arange(len(candidates)) != self_index
    return float(1 - np.count_nonzero(distances[other] <= distances[self_index]) / other.sum())


def feature_transform(mode, selector, n_features):
    """Return a mask and coordinate scaling, or None for an unavailable DE test."""
    if mode == "Global":
        return np.ones(n_features, dtype=bool), np.ones(n_features)
    if mode == "Weighted":
        w = np.asarray(selector["weights"])
        if w.shape != (n_features,) or not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1):
            raise ValueError("Expected normalized full-feature weights")
        mask = w > 0
        # For EMD, sum_j d*w_j*(x_j-y_j)^2 is the weighted ground metric.
        # Uniform weights reproduce the original geometry AND blur exactly.
        return mask, np.sqrt(n_features * w[mask])
    if mode == "DE-filtered":
        mask = selector["mask"]
        if mask is None:
            return None
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (n_features,) or not mask.any():
            raise ValueError("Invalid DE mask")
        return mask, np.ones(mask.sum())
    raise ValueError(mode)


def make_sinkhorn(settings):
    import torch
    from geomloss import SamplesLoss
    device = ("cuda" if torch.cuda.is_available() else "cpu") if settings.device == "auto" else settings.device
    loss_fn = SamplesLoss("sinkhorn", p=2, blur=0.05, backend=settings.sinkhorn_backend).to(device)

    def evaluate(actual, predicted):
        # Retain the source dtype for the unweighted reference calculation.
        dtype = np.result_type(actual.dtype, predicted.dtype, np.float32)
        with torch.no_grad():
            a = torch.as_tensor(np.ascontiguousarray(actual, dtype=dtype), device=device)
            p = torch.as_tensor(np.ascontiguousarray(predicted, dtype=dtype), device=device)
            value = float(loss_fn(p, a).detach().cpu())
        return value

    return evaluate


class SavedPCA:
    """The same saved-loadings PCA projection as the supplied Kang CPA notebook."""
    def __init__(self, data):
        if "pca" not in data.uns or "PCs" not in data.varm:
            raise ValueError("Missing saved Kang PCA loadings")
        params = data.uns["pca"]["params"]
        self.mask = None
        if params.get("use_highly_variable", False) and "highly_variable" in data.var:
            self.mask = data.var.highly_variable.to_numpy(dtype=bool)
        self.loadings = np.asarray(data.varm["PCs"])
        X = dense(data.X)
        if self.mask is not None:
            self.loadings, X = self.loadings[self.mask], X[:, self.mask]
        self.mean = X.mean(axis=0) if params.get("zero_center", True) else None
        self.rank = data.uns["pca"].get("pca_rank")

    def transform(self, values):
        values = dense(values)
        if self.mask is not None:
            values = values[:, self.mask]
        if self.mean is not None:
            values = values - self.mean
        result = values @ self.loadings
        return result[:, :self.rank].astype(np.float32)


def score_fold(data, actual, predictions, split, fold, author, selectors, settings,
               emd=None, reduced_model=None):
    """One loss per condition/model/metric/mode, with explicit undefined reasons."""
    if set(predictions) != {"scLEMBAS", "CPA"}:
        raise ValueError("Expected scLEMBAS and CPA")
    emd = make_sinkhorn(settings) if emd is None else emd
    conditions = sorted(split["test_conds"])
    A = {c: dense(actual[actual.obs.condition.astype(str).eq(c)].X) for c in conditions}
    P = {name: {c: dense(pred[pred.obs.condition.astype(str).eq(c)].X) for c in conditions}
         for name, pred in predictions.items()}
    for arrays in [A] + list(P.values()):
        if any(not len(v) or not np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("Empty or non-finite observed/predicted condition")
    features = data.n_vars
    observed_means = {c: A[c].mean(axis=0) for c in conditions}
    predicted_means = {name: np.vstack([v[c].mean(axis=0) for c in conditions]) for name, v in P.items()}
    test_mean = dense(actual.X).mean(axis=0)
    source_conditions = {source_condition(c, author) for c in conditions}
    sources = data[data.obs.condition.astype(str).isin(source_conditions)]
    control_mean = dense(sources.X).mean(axis=0)
    rows = []
    for i, condition in enumerate(conditions):
        cell_type, perturbation = condition.split("^", 1)
        selector = selectors[(fold, condition)]
        for mode in FEATURE_MODES:
            transform = feature_transform(mode, selector, features)
            for metric in METRICS:
                reason = ""
                if transform is None:
                    reason = "Fewer than the minimum number of eligible DE features"
                # The supplied Kang random-baseline notebook explicitly omits
                # this cosine geometry: CTRL and STIM are both held-out targets.
                if metric == "Cosine residual" and author == "Kang":
                    reason = "Kang random-baseline cosine geometry is undefined for mixed CTRL/STIM targets"
                for name in predictions:
                    value = np.nan
                    if not reason:
                        mask, scale = transform
                        if metric == "Cosine residual":
                            weights = selector["weights"][mask] if mode == "Weighted" else None
                            origin = selector.get("delta_mean", control_mean)
                            value = cosine_residual(observed_means[condition][mask], predicted_means[name][i, mask],
                                                    origin[mask], test_mean[mask], weights)
                        elif metric == "Rank":
                            weights = selector["weights"][mask] if mode == "Weighted" else None
                            value = rank_one_condition(observed_means[condition][mask], predicted_means[name][:, mask], i, weights)
                        elif metric == "EMD":
                            a, p = A[condition][:, mask], P[name][condition][:, mask]
                            if mode == "Weighted":
                                a, p = a * scale.astype(a.dtype), p * scale.astype(p.dtype)
                            value = emd(a, p)
                    undefined = reason or ("Zero cosine vector or fewer than two rank candidates" if not np.isfinite(value) else "")
                    rows.append(dict(dataset=author, fold=fold, condition=condition, cell_type=cell_type,
                        perturbation=perturbation, metric=metric, feature_mode=mode, space=FULL_SPACE,
                        model=name, value=value, reason=undefined, n_actual=len(A[condition]),
                        n_predicted=len(P[name][condition]), n_features=0 if transform is None else int(transform[0].sum()),
                        n_candidates=len(conditions) if metric == "Rank" else np.nan))
        # Existing reduced-space EMD is kept as a supplementary global metric.
        # Original TF weights/DE masks are not assigned to PCA/PLS coordinates.
        if reduced_model is not None:
            for name in predictions:
                a = reduced_model.transform(A[condition])
                p = reduced_model.transform(P[name][condition])
                rows.append(dict(dataset=author, fold=fold, condition=condition, cell_type=cell_type,
                    perturbation=perturbation, metric="EMD", feature_mode="Global", space="Reduced space",
                    model=name, value=emd(a, p), reason="", n_actual=len(a), n_predicted=len(p),
                    n_features=a.shape[1], n_candidates=np.nan))
    return pd.DataFrame(rows)


def summarize_scores(scores, settings):
    """Paired condition-level Wilcoxon tests; signed gain is always scLEMBAS-positive."""
    keys = ["dataset", "reference_grouping", "reference_pair", "space", "metric", "feature_mode"]
    if scores.duplicated(keys + ["fold", "condition", "model"]).any():
        raise ValueError("Duplicate model / condition scores")
    rows = []
    for labels, frame in scores.groupby(keys, sort=False):
        pair = frame.pivot(index=["fold", "condition"], columns="model", values="value")
        pair = pair.reindex(columns=["scLEMBAS", "CPA"])
        complete = np.isfinite(pair).all(axis=1)
        usable = pair.loc[complete]
        direction = 1 if labels[4] == "Rank" else -1
        gain = direction * (usable.scLEMBAS - usable.CPA)
        mean_gain = float(gain.mean()) if len(gain) else np.nan
        d_gain, pval = np.nan, np.nan
        if len(gain) >= 2:
            sd = gain.std(ddof=1)
            d_gain = float(mean_gain / sd) if sd > 0 else (0. if mean_gain == 0 else float(np.copysign(np.inf, mean_gain)))
            alternative = "two-sided" if settings.test_type == "two-sided" else "greater"
            pval = 1. if gain.eq(0).all() else float(stats.wilcoxon(gain, alternative=alternative).pvalue)
        reasons = sorted(set(frame.loc[frame.reason.ne(""), "reason"]))
        rows.append(dict(zip(keys, labels), n_total=len(pair), n_pairs=len(usable),
            mean_sclembas=usable.scLEMBAS.mean(), mean_cpa=usable.CPA.mean(), mean_gain=mean_gain,
            d_gain=d_gain, pval=pval, reason="; ".join(reasons), loss_source="pertestgroup",
            test_type=settings.test_type, fdr_scope=settings.fdr_scope))
    result = pd.DataFrame(rows)
    result["bh_fdr"] = np.nan
    family = (["dataset", "reference_grouping", "space", "metric", "feature_mode"]
              if settings.fdr_scope == "within_metric" else ["dataset", "reference_grouping", "space"])
    for indices in result.groupby(family, sort=False).groups.values():
        valid = result.loc[indices, "pval"].dropna()
        if len(valid):
            result.loc[valid.index, "bh_fdr"] = stats.false_discovery_control(valid.to_numpy(), method="bh")
    result["direction_win"] = result.mean_gain.gt(0) & result.n_pairs.ge(2)
    result["significant_win"] = result.direction_win & result.bh_fdr.le(settings.fdr_alpha)
    result["fdr_alpha"] = settings.fdr_alpha
    return result


def make_win_tables(comparisons, authors=("McCauley", "Kang")):
    index = pd.MultiIndex.from_product([METRICS, FEATURE_MODES, REFERENCE_GROUPINGS],
                                      names=["Metric", "Features", "Pair selected for"])
    significant = pd.DataFrame("N/A", index=index, columns=list(authors))
    direction = significant.copy()
    for row in comparisons.loc[comparisons.space.eq(FULL_SPACE)].itertuples():
        key = (row.metric, row.feature_mode, row.reference_grouping)
        if row.n_pairs >= 2 and pd.notna(row.pval):
            significant.loc[key, row.dataset] = "Y" if row.significant_win else "N"
            direction.loc[key, row.dataset] = "Y" if row.direction_win else "N"
    return significant, direction


def preflight(data_path, authors=("McCauley", "Kang"), settings=Settings(), prediction_mode="saved"):
    rows = []
    root = Path(data_path)
    for author in authors:
        inputs = [("TF activity", root / "processed" / DATASETS[author]["tf_file"]),
                  ("CV splits", root / "processed" / f"{author}_5foldCV_splits.json"),
                  ("scLEMBAS predictions", root / "processed" / f"{author}_scLEMBAS_model_predictions.pickle")]
        for fold in range(5):
            file = (root / "processed" / f"{author}_CPA_fold{fold}_prediction.h5ad" if prediction_mode == "saved"
                    else root / "interim" / "cpa_models" / f"trained_CPA_{author}_fold{fold}" / "model.pt")
            inputs.append((f"CPA fold {fold}", file))
        if settings.include_reduced and author == "McCauley":
            inputs.append(("Saved PLS", root / "interim" / "McCauley_test_condition_PLS_models.pickle"))
        for kind, path in inputs:
            rows.append(dict(dataset=author, input=kind, present=path.is_file(), path=str(path)))
    rankings_path = root / "processed" / "pseudobulk_DRF_rankings.csv"
    rows.append(dict(dataset="Both", input="Current DRF rankings", present=rankings_path.is_file(), path=str(rankings_path)))
    # Missing alternative condition DE is calculated in the exploration.
    # Existing but stale canonical DE is rejected by load_condition_selectors.
    return pd.DataFrame(rows)


def run_exploration(data_path, output_dir, settings=Settings(), authors=("McCauley", "Kang"),
                    prediction_mode="saved", progress=print):
    """Read canonical inputs; write ONLY to a new exploration output directory."""
    if prediction_mode not in {"saved", "generate"}:
        raise ValueError("prediction_mode must be 'saved' or 'generate'")
    inventory = preflight(data_path, authors, settings, prediction_mode)
    if not inventory.present.all():
        missing = inventory.loc[~inventory.present, "path"].tolist()
        raise FileNotFoundError("Missing analysis inputs:\n" + "\n".join(missing))
    from pseudobulk_utils import load_reference_protocol, get_de_path
    delta_choices, contrast_choices = load_reference_protocol(data_path=data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "manifest.json").exists():
        raise FileExistsError("Choose a new output directory for this exploratory run")
    manifest = dict(schema=SCHEMA, settings=asdict(settings), prediction_mode=prediction_mode,
                    inputs=[], protocols={}, completed=False)
    # Fingerprint each input once, including predictions, splits, TF data and the
    # DE/ranking files. Older canonical CPA predictions lack model provenance;
    # label/source matching verifies their alignment, not their training history.
    for path in inventory.path.drop_duplicates():
        manifest["inputs"].append(file_fingerprint(path))
    de_inputs = {str(get_de_path(data_path, author, contrast_choices[grouping]))
                 for author in authors for grouping in REFERENCE_GROUPINGS}
    for path in sorted(de_inputs):
        if Path(path).is_file():
            manifest["inputs"].append(file_fingerprint(path))
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    records, audits = [], []
    for author in authors:
        progress(f"{author}: reading observed data, explicit folds, current DE and saved scLEMBAS predictions")
        data = read_dataset(data_path, author)
        splits = read_splits(data_path, data, author)
        protocols, selection_cache = {}, {}
        for reference_grouping in REFERENCE_GROUPINGS:
            pair = f"{delta_choices[reference_grouping]}/{contrast_choices[reference_grouping]}"
            if pair in selection_cache:
                selectors, first_protocol = selection_cache[pair]
                protocol = dict(first_protocol, reference_grouping=reference_grouping)
            else:
                selectors, protocol = load_condition_selectors(
                    data_path, author, data, settings, splits, reference_grouping, output_dir)
                selection_cache[pair] = (selectors, protocol)
            protocols[reference_grouping] = (selectors, protocol)
            manifest["protocols"][f"{author}/{reference_grouping}"] = protocol
        with (Path(data_path) / "processed" / f"{author}_scLEMBAS_model_predictions.pickle").open("rb") as handle:
            merged = pickle.load(handle)
        reduced = None
        if settings.include_reduced:
            if author == "McCauley":
                with (Path(data_path) / "interim" / "McCauley_test_condition_PLS_models.pickle").open("rb") as handle:
                    reduced = pickle.load(handle)
            else:
                reduced = SavedPCA(data)
        emd = make_sinkhorn(settings)
        for fold in range(5):
            progress(f"{author}: fold {fold + 1}/5")
            split = splits[str(fold)]
            audit = dict(dataset=author, fold=fold, **validate_split(data, split, author))
            actual, sclembas = load_sclembas_fold(merged, data, split, fold, author)
            if prediction_mode == "saved":
                source = Path(data_path) / "processed" / f"{author}_CPA_fold{fold}_prediction.h5ad"
                cpa = align_prediction(read_adata(source), sclembas, data, split, author)
                audit["prediction_provenance"] = "Canonical saved prediction; original checkpoint history is not certified"
            else:
                cpa = generate_cpa_prediction(data_path, data, split, fold, author, sclembas, settings)
                cpa.write_h5ad(output_dir / f"{author}_CPA_fold{fold}_prediction.h5ad")
                audit["prediction_provenance"] = "Generated from current checkpoint with validated source inputs"
            audit["source_pairs_match"] = True
            audit["feature_order_match"] = True
            audits.append(audit)
            latent = (reduced[fold] if author == "McCauley" else reduced) if settings.include_reduced else None
            by_pair, fold_scores = {}, []
            for reference_grouping, (selectors, protocol) in protocols.items():
                pair = protocol["reference_pair"]
                if pair not in by_pair:
                    by_pair[pair] = score_fold(data, actual, {"scLEMBAS": sclembas, "CPA": cpa}, split,
                        fold, author, selectors, settings, emd=emd, reduced_model=latent)
                fold_scores.append(by_pair[pair].assign(**protocol))
            scores = pd.concat(fold_scores, ignore_index=True)
            scores.to_csv(output_dir / f"{author}_fold{fold}_scores.csv", index=False)
            records.append(scores)
        del data, merged
        gc.collect()
    scores = pd.concat(records, ignore_index=True)
    comparisons = summarize_scores(scores, settings)
    significant, direction = make_win_tables(comparisons, authors)
    scores.to_csv(output_dir / "condition_scores.csv", index=False)
    comparisons.to_csv(output_dir / "paired_statistics.csv", index=False)
    pd.DataFrame(audits).to_csv(output_dir / "fold_audit.csv", index=False)
    significant.to_csv(output_dir / "table1_significant_wins.csv")
    direction.to_csv(output_dir / "table2_direction_wins.csv")
    for number, title, table in [(1, "Significant scLEMBAS wins", significant),
                                  (2, "scLEMBAS advantage in effect-size direction", direction)]:
        html = "<!doctype html><meta charset='utf-8'><title>CPA comparison</title>"
        html += "<style>body{font:15px system-ui;margin:2em}table{border-collapse:collapse}td,th{padding:6px 14px;border:1px solid #ddd}</style>"
        html += f"<h1>{title}</h1>" + table.to_html()
        (output_dir / f"table{number}.html").write_text(html)
    manifest["completed"] = True
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return scores, comparisons, significant, direction
