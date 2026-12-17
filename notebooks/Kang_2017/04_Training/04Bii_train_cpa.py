#!/usr/bin/env python
# coding: utf-8

# In[1]:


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



# In[2]:


data_path = '/home/hmbaghda/orcd/pool/scLEMBAS/analysis'
author = 'Kang'

cat_col = 'seurat_annotations'
pert_col = 'stim'
ctrl_pert = 'CTRL'

def get_split(fold, author):
    with open(os.path.join(data_path, 'processed', author + '_5foldCV_splits.json'), "r") as f:
        all_splits = json.load(f)

    if type(fold) == int:
        fold = str(fold)
    return all_splits[fold]


# In[3]:


tf_adata = sc.read_h5ad(os.path.join(data_path, "processed", author + "_tf_activity.h5ad"))


# Following [this](https://cpa-tools.readthedocs.io/en/latest/tutorials/Kang.html) tutorial:

# In[ ]:


model_params = {
    "n_latent": 64,               # CPA latent size; Kang's signaling-node space has no direct equivalent.
    "recon_loss": "gauss",        # Appropriate for continuous, signed TF activity.
    "doser_type": "linear",       # Appropriate for the binary condition encoded at unit dosage.

    "n_hidden_encoder": 128,      # CPA architecture choice; Kang uses data-derived, tapered VAE widths.
    "n_layers_encoder": 2,        # Matches Kang's two VAE hidden layers.
    "n_hidden_decoder": 128,      # CPA architecture choice: symmetric with its encoder.
    "n_layers_decoder": 2,        # CPA architecture choice; scLEMBAS uses the signaling network downstream.

    "use_batch_norm_encoder": True,   # Matches Kang's VAE batch normalization.
    "use_layer_norm_encoder": False,  # Matches Kang's vae_layer_norm=False.
    "use_batch_norm_decoder": False,  # CPA decoder normalization choice.
    "use_layer_norm_decoder": True,   # CPA decoder normalization choice.

    "dropout_rate_encoder": 0.7,  # Matches Kang's vae_dropout_rate.
    "dropout_rate_decoder": 0.7,  # CPA decoder choice: mirrors encoder dropout.

    "variational": True,         # Matches Kang's use of a variational encoder.
    "seed": 888,                 # Matches the default seed in your Kang initialization function.
}


trainer_params = {
    # Training schedule
    "n_epochs_kl_warmup": None,   # No KL warmup.
                                 # Does NOT match Kang's scaling_KL=1e-3:
                                 # CPA uses its full KL weight without warmup.

    "n_epochs_pretrain_ae": 200,  # Approximates Kang's n_adversarial_start=200.
                                 # CPA still trains its classifiers during pretraining.

    "n_epochs_adv_warmup": 400,   # Linear adversarial ramp over approximately epochs 200–600.
                                 # Kang instead uses separate nonlinear power curves.

    "n_epochs_mixup_warmup": 0,   # No mixup in the supplied Kang configuration.
    "mixup_alpha": 0.0,          # Disables mixup.

    # Adversarial updates
    "adv_steps": None,           # One AE update and one joint classifier update per batch.
                                 # Does not reproduce Kang's five repeated updates
                                 # for each discriminator per batch.

    # Classifier architecture
    "n_hidden_adv": 64,          # Compact CPA width; does not reproduce Kang's
                                 # tapered discriminator widths [768, 512, 256].
    "n_layers_adv": 3,           # Matches the three hidden layers of both Kang discriminators.

    "use_batch_norm_adv": False, # Matches the supplied implementation:
                                 # batch_momentum=0 skips BatchNorm construction.
    "use_layer_norm_adv": False, # Matches Kang's layer_norm=False.
    "dropout_rate_adv": 0.1,     # Matches BOTH Kang discriminators.

    # Adversarial objective
    "reg_adv": 20.0,             # CPA coefficient; no exact numerical correspondence
                                 # to Kang's separate maxima of 8 (perturbation)
                                 # and 12 (cell type), given different loss scaling.

    "pen_adv": 5.0,              # CPA-specific classifier gradient penalty.
                                 # Separate from Kang's discriminator L2 regularization.

    "adv_loss": "cce",           # Cross-entropy classification.
                                 # Does not reproduce Kang's label smoothing of 0.1.

    # Optimizers
    "lr": 5e-4,                 # Matches Kang's VAE peak learning rate.
                                 # CPA shares this optimizer with condition/covariate
                                 # embeddings; no separate signaling-network optimizer.

    "wd": 1e-5,                 # Numerically matches Kang's VAE lambda_l2.
                                 # Adam weight decay and explicit L2 penalties
                                 # need not produce identical regularization.

    "adv_lr": 1e-3,             # Matches both Kang discriminators' peak learning rate.
    "adv_wd": 1e-3,             # Numerically matches discriminator_lambda_L2.
                                 # Kang uses spectral_norm=False.

    "doser_lr": 3e-4,           # CPA-specific setting; no separate Kang doser optimizer.
    "doser_wd": 4e-7,           # CPA-specific setting; no direct Kang counterpart.

    # CPA training controls
    "do_clip_grad": True,       # Retains CPA gradient clipping.
    "gradient_clip_value": 1.0, # Retains the existing CPA clipping threshold.

    "step_size_lr": 10,         # Retains CPA's StepLR configuration.
                                 # Does not reproduce Kang's cosine warmup/restarts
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




    n_train = len(split["train_barcodes"])
    n_batches = 22
    batch_size = max(1, int(np.round(n_train / n_batches)))

    while n_train % batch_size == 1:
        batch_size += 1

    print('Training cells: {} | Batch size: {} | Final batch size: {}'.format(
        n_train, batch_size, n_train % batch_size or batch_size
    ))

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

