"""Test the override against the actual supplied CPA.train source, without a GPU.

Run with --cpa-source pointing to an extracted cpa/_model.py from the supplied
wheel, or run discovery in an environment with CPA installed. Neural training
objects are stubs; the original train method and its class-counting block run.
"""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
import types
from typing import Optional, Union
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpa_training_weights import train_cpa_with_train_only_weights

if "--cpa-source" in sys.argv:
    i = sys.argv.index("--cpa-source")
    SOURCE = Path(sys.argv[i + 1])
    del sys.argv[i:i + 2]
else:
    spec = importlib.util.find_spec("cpa")
    SOURCE = Path(spec.origin).parent / "_model.py" if spec is not None else None


class MetadataOnlyAnnData:
    def __init__(self, obs):
        self.obs = obs
        self.n_obs = len(obs)

    def __getitem__(self, mask):
        return MetadataOnlyAnnData(self.obs.loc[mask])

    def __len__(self):
        return self.n_obs


def fixture():
    module = types.ModuleType("cpa._model")
    package = types.ModuleType("cpa")
    package.__path__ = []
    package._model = module
    captured = {}

    class Plan:
        def __init__(self, *args, **kwargs):
            captured["plan_args"] = args
            captured["plan_kwargs"] = kwargs
            self.epoch_history = {}
            if captured.get("raise_plan"):
                raise RuntimeError("deliberate training-plan failure")

    class Splitter:
        def __init__(self, *args, **kwargs):
            captured["split_args"] = args
            captured["split_kwargs"] = kwargs

    class Callback:
        def __init__(self, **kwargs):
            pass

    class Runner:
        def __init__(self, model, **kwargs):
            captured["runner_kwargs"] = kwargs

        def __call__(self):
            captured["runner_called"] = True

    if SOURCE is None or not SOURCE.is_file():
        raise RuntimeError("Supply --cpa-source /path/to/cpa/_model.py or install CPA.")
    tree = ast.parse(SOURCE.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "CPA")
    train = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "train")
    module.__dict__.update(dict(Optional=Optional, Union=Union, np=np, pd=pd,
        tqdm=lambda values: values, CPA_REGISTRY_KEYS=types.SimpleNamespace(PERTURBATION_KEY="stim"),
        CPATrainingPlan=Plan, AnnDataSplitter=Splitter, DataSplitter=Splitter,
        EarlyStopping=Callback, SaveBestState=Callback, TrainRunner=Runner))
    exec(compile(ast.Module(body=[train], type_ignores=[]), str(SOURCE), "exec"), module.__dict__)

    class Model:
        train = module.train

        def save(self, path, **kwargs):
            captured["save"] = (path, kwargs)

    model = Model()
    obs = pd.DataFrame({"stim": pd.Categorical(["CTRL"] * 80 + ["STIM"] * 20)},
                       index=[f"cell{i}" for i in range(100)])
    model.adata = MetadataOnlyAnnData(obs)
    model.adata_manager = types.SimpleNamespace(registry={"field_registries": {
        "stim": {"state_registry": {"categorical_mapping": np.array(["CTRL", "STIM"])}}}})
    # Full frequencies 80/20; training frequencies 50/50.
    model.train_indices = np.array(list(range(20)) + list(range(80, 100)))
    model.test_indices = np.array(list(range(20, 80)))
    model.valid_indices = np.array([], dtype=int)
    model.covars_encoder = {"cell_type": {"A": 0, "B": 1}}
    model.module = object()
    return model, package, module, captured


class TrainingWeightsTests(unittest.TestCase):
    def test_only_constructor_weights_change_and_native_flow_is_retained(self):
        model, package, module, captured = fixture()
        original_data = model.adata
        original_obs = model.adata.obs.copy(deep=True)
        original_registry = copy.deepcopy(model.adata_manager.registry)
        original_indices = model.train_indices.copy()
        original_plan = module.CPATrainingPlan
        with patch.dict(sys.modules, {"cpa": package, "cpa._model": module}):
            # Execute the original, unmodified method first.
            model.train(max_epochs=600, batch_size=23, plan_kwargs={"reg_adv": 20.0}, save_path="test-original")
            self.assertEqual(captured["plan_kwargs"]["drug_weights"], [.25, 4.0])
            old_split = captured["split_kwargs"].copy()
            captured.clear()
            result = train_cpa_with_train_only_weights(model, max_epochs=600, batch_size=23,
                plan_kwargs={"reg_adv": 20.0}, save_path="test-corrected")
        self.assertIsNone(result)
        self.assertEqual(captured["plan_kwargs"]["drug_weights"], [1.0, 1.0])
        self.assertEqual(captured["plan_kwargs"]["reg_adv"], 20.0)
        self.assertEqual(captured["plan_kwargs"]["n_adv_perts"], 2)
        self.assertEqual(captured["runner_kwargs"]["max_epochs"], 600)
        self.assertTrue(captured["runner_called"])
        self.assertEqual(captured["save"], ("test-corrected", {"overwrite": True}))
        self.assertEqual(captured["split_kwargs"]["batch_size"], old_split["batch_size"])
        for key in ["train_indices", "valid_indices", "test_indices"]:
            np.testing.assert_array_equal(captured["split_kwargs"][key], old_split[key])
        self.assertIs(model.adata, original_data)
        pd.testing.assert_frame_equal(model.adata.obs, original_obs)
        np.testing.assert_array_equal(model.train_indices, original_indices)
        np.testing.assert_array_equal(model.adata_manager.registry["field_registries"]["stim"]
            ["state_registry"]["categorical_mapping"], original_registry["field_registries"]["stim"]
            ["state_registry"]["categorical_mapping"])
        self.assertIs(module.CPATrainingPlan, original_plan)

    def test_existing_class_order_is_preserved(self):
        model, package, module, captured = fixture()
        model.train_indices = np.array(list(range(60)) + list(range(80, 100)))
        model.adata_manager.registry["field_registries"]["stim"]["state_registry"]["categorical_mapping"] = np.array(["STIM", "CTRL"])
        with patch.dict(sys.modules, {"cpa": package, "cpa._model": module}):
            train_cpa_with_train_only_weights(model, max_epochs=1, save_path=False)
        np.testing.assert_allclose(captured["plan_kwargs"]["drug_weights"], [3.0, 1.0/3.0])

    def test_constructor_override_restores_on_failure(self):
        model, package, module, captured = fixture()
        captured["raise_plan"] = True
        original_plan = module.CPATrainingPlan
        with patch.dict(sys.modules, {"cpa": package, "cpa._model": module}):
            with self.assertRaisesRegex(RuntimeError, "deliberate"):
                train_cpa_with_train_only_weights(model, max_epochs=1)
        self.assertIs(module.CPATrainingPlan, original_plan)

    def test_missing_or_invalid_training_indices_are_rejected(self):
        for indices in [None, [], [0, 0], [-1], [100]]:
            model, package, module, captured = fixture()
            model.train_indices = indices
            with patch.dict(sys.modules, {"cpa": package, "cpa._model": module}):
                with self.assertRaises(ValueError):
                    train_cpa_with_train_only_weights(model)
            self.assertNotIn("runner_called", captured)

    def test_unseen_training_perturbation_is_rejected(self):
        model, package, module, captured = fixture()
        model.train_indices = np.arange(20)
        with patch.dict(sys.modules, {"cpa": package, "cpa._model": module}):
            with self.assertRaisesRegex(ValueError, "absent from training"):
                train_cpa_with_train_only_weights(model)
        self.assertNotIn("runner_called", captured)


if __name__ == "__main__":
    unittest.main()
