#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import json

import numpy as np
import pandas as pd

import matplotlib

import cpa
from cpa_runtime import DisableValidationCallbacks

import scanpy as sc

# import os, sys
# sclembas = '/home/hmbaghda/Projects/scLEMBAS'
# sys.path.insert(1, os.path.join(sclembas))
# from scLEMBAS import io

# to read in anndata from older version
import h5py
from anndata._io.specs.registry import _REGISTRY, IOSpec

@_REGISTRY.register_read(h5py.Dataset, IOSpec("null", "0.1.0"))
def read_null(elem, *, _reader):
    return None


# In[ ]:


data_path = '/home/hmbaghda/orcd/pool/scLEMBAS/analysis'
author = 'McCauley'

cat_col = 'cell_type'
pert_col = 'ligand'
ctrl_pert = 'CTRL'

def get_split(fold, author):
    with open(os.path.join(data_path, 'processed', author + '_5foldCV_splits.json'), "r") as f:
        all_splits = json.load(f)

    if type(fold) == int:
        fold = str(fold)
    return all_splits[fold]


# In[ ]:


tf_adata = sc.read_h5ad(os.path.join(data_path, "processed", author + "_consensus_tf_activity.h5ad"))


# Following [this](https://cpa-tools.readthedocs.io/en/latest/tutorials/Kang.html) tutorial, with McCauley-specific settings matched to `McCauley_utils.initialize_mod_and_trainer` where possible.
# 
# CPA shares adversarial depth and dropout settings across its classifiers. The retained depth of three matches the cell-type discriminator; dropout of 0.3 matches the perturbation discriminator. These settings do not reproduce both scLEMBAS discriminators exactly.
# 

# In[ ]:


model_params = {
    "n_latent": 64,               # CPA latent size; the signaling-node space has no direct equivalent.
    "recon_loss": "gauss",        # Appropriate for continuous, signed TF activity.
    "doser_type": "linear",       # Single ligands encoded at unit dosage.

    "n_hidden_encoder": 128,      # CPA architecture choice; scLEMBAS uses data-derived, tapered widths.
    "n_layers_encoder": 3,        # Matches McCauley's three VAE hidden layers.
    "n_hidden_decoder": 128,      # CPA decoder width; retained from the existing configuration.
    "n_layers_decoder": 2,        # CPA architecture choice; scLEMBAS uses the signaling network downstream.

    "use_batch_norm_encoder": True,   # Matches McCauley's use of VAE batch normalization.
    "use_layer_norm_encoder": False,  # Matches McCauley's vae_layer_norm=False.
    "use_batch_norm_decoder": False,  # CPA decoder normalization choice.
    "use_layer_norm_decoder": True,   # CPA decoder normalization choice.

    "dropout_rate_encoder": 0.7,  # Matches McCauley's vae_dropout_rate.
    "dropout_rate_decoder": 0.7,  # CPA decoder choice: mirrors encoder dropout.

    "variational": True,         # Matches McCauley's use of a variational encoder.
    "seed": 888,                 # Matches the current McCauley initialization function.
}


trainer_params = {
    # Training schedule
    "n_epochs_kl_warmup": None,   # No KL warmup.
                                 # Does NOT match McCauley's scaling_KL=5e-3:
                                 # CPA retains its own KL weighting.

    "n_epochs_pretrain_ae": 200,  # Approximates McCauley's n_adversarial_start=200.
                                 # CPA still trains its classifiers during pretraining.

    "n_epochs_adv_warmup": 400,   # Linear adversarial ramp over approximately epochs 200–600.
                                 # McCauley instead uses separate nonlinear power curves.

    "n_epochs_mixup_warmup": 0,   # No mixup in the supplied McCauley configuration.
    "mixup_alpha": 0.0,          # Disables mixup.

    # Adversarial updates
    "adv_steps": None,           # One AE update and one joint classifier update per batch.
                                 # Does not reproduce McCauley's ten repeated updates
                                 # for each discriminator per batch.

    # Classifier architecture
    "n_hidden_adv": 64,          # Compact CPA width; does not reproduce McCauley's
                                 # data-derived, tapered discriminator widths.
    "n_layers_adv": 3,           # Matches the cell-type discriminator depth, not the
                                 # six-layer perturbation discriminator. CPA shares this setting.

    "use_batch_norm_adv": False, # Matches McCauley's batch_momentum=None.
    "use_layer_norm_adv": False, # Matches McCauley's layer_norm=False.
    "dropout_rate_adv": 0.3,     # Matches the perturbation discriminator, not the cell-type
                                 # discriminator (0.1). CPA shares this setting across classifiers.

    # Adversarial objective
    "reg_adv": 20.0,             # CPA coefficient; no exact numerical correspondence
                                 # to McCauley's separate maxima of 10 (perturbation)
                                 # and 11 (cell type), given different loss scaling.

    "pen_adv": 5.0,              # CPA-specific classifier gradient penalty.
                                 # Does not reproduce McCauley's spectral normalization.

    "adv_loss": "cce",           # Cross-entropy classification.
                                 # Does not reproduce McCauley's label smoothing of 0.1.

    # Optimizers
    "lr": 5e-4,                 # Matches McCauley's VAE peak learning rate.
                                 # CPA shares this optimizer with the decoder and embeddings;
                                 # there is no separate signaling-network optimizer.

    "wd": 1e-7,                 # Numerically matches McCauley's VAE lambda_l2.
                                 # CPA applies Adam weight decay to the AE and embeddings;
                                 # scLEMBAS uses explicit penalties on separate parameter groups.

    "adv_lr": 1e-3,             # Matches both McCauley discriminators' peak learning rate.
    "adv_wd": 0.0,              # Matches their zero explicit discriminator L2 coefficient.
                                 # McCauley instead uses spectral normalization;
                                 # CPA retains its own gradient penalty above.

    "doser_lr": 3e-4,           # CPA-specific setting; no separate McCauley doser optimizer.
    "doser_wd": 4e-7,           # CPA-specific setting; no direct McCauley counterpart.

    # CPA training controls
    "do_clip_grad": True,       # Retains CPA gradient clipping.
    "gradient_clip_value": 1.0, # Retains the existing CPA clipping threshold.

    "step_size_lr": 10,         # Retains CPA's StepLR configuration.
                                 # Does not reproduce McCauley's cosine warmup/restarts
                                 # or its minimum learning rates.
}


# # Train

# In[ ]:


def train_model(fold):
    import random
    import torch

    seed = model_params["seed"] 
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


    tf_adata_model = tf_adata.copy()

    # CPA SETUP
    split = get_split(fold=fold, author=author)
    tf_adata_model.obs["split"] = "train"
    tf_adata_model.obs.loc[split["test_barcodes"], "split"] = "test"

    cpa.CPA.setup_anndata(
        tf_adata_model,
        perturbation_key=pert_col,
        control_group=ctrl_pert,
        dosage_key=None,
        categorical_covariate_keys=[cat_col],
        is_count_data=False,
        deg_uns_key=None,
        deg_uns_cat_key=None,
        max_comb_len=1,
    )

    # model setup
    model = cpa.CPA(
        adata=tf_adata_model,
        split_key="split",
        train_split="train",
        valid_split=[],
        test_split="test",
        **model_params,
    )


    batch_size = int(np.round(len(split["train_barcodes"]) / 15))

    n_epochs = 600 # 20
    model.train(
        max_epochs=n_epochs, # as in McCauley
        use_gpu=True,             

        batch_size=batch_size,    
        plan_kwargs=trainer_params,  
        early_stopping_patience=n_epochs, # prevents early stopping
        check_val_every_n_epoch=20,

        # Disable validation and retain the final trained weights.
        callbacks=[DisableValidationCallbacks()],
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,

        deterministic=True,
        benchmark=False,

        save_path=os.path.join(data_path, 'interim', "cpa_models", "trained_CPA_{}_fold{}".format(author, fold)),                       
    )


# In[ ]:


n_folds = 5
for fold in range(n_folds):
    print('Begin CPA training: fold {} of {}'.format(fold + 1, n_folds))
    train_model(fold = fold)

