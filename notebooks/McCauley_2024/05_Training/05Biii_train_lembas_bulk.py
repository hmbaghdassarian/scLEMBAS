#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os

import sys
sys.path.insert(1, '../.')
from McCauley_utils import all_data

sclembas = '/home/hmbaghda/Projects/scLEMBAS'
sys.path.insert(1, os.path.join(sclembas))
from scLEMBAS.utilities import clear_memory 


# In[2]:


seed = 888
data_path = '/home/hmbaghda/orcd/pool/scLEMBAS/analysis'
author = 'McCauley'

n_cores = 30
os.environ["OMP_NUM_THREADS"] = str(1)
os.environ["MKL_NUM_THREADS"] = str(1)
os.environ["OPENBLAS_NUM_THREADS"] = str(1)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(1)
os.environ["NUMEXPR_NUM_THREADS"] = str(1)


# In[3]:


(sn_ppis, tf_adata, adata, expr, source_label, target_label, weight_label, 
 stimulation_label, inhibition_label, cat_col, pert_col, ctrl_pert) = all_data


# # Set up for Training

# In[4]:


from typing import Dict, List, Union
import time

import torch
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from McCauley_utils import get_split

import sys
lembas = '../../../env_setup/lembas_bulk_setup/LEMBAS_GPU'
sys.path.insert(1, os.path.join(lembas))
from LEMBAS.model.bionetwork import SignalingModel
import LEMBAS.utilities as lembas_utils
from LEMBAS.model.train import HYPER_PARAMS, ModelData

device = "cuda" if torch.cuda.is_available() else "cpu"

X_in = pd.get_dummies(tf_adata.obs[pert_col]).astype(int)
X_in.drop(columns = ctrl_pert, inplace = True) # all 0s
y_out = tf_adata.to_df().copy()


# In[5]:


def train_lembas_bulk(fold):
    split = get_split(fold = fold, author = author)


    # -------------------- Model Setup -------------------- #

    bionet_params = {
        'target_steps': 100, 
        'max_steps': 120, 
        'exp_factor': 50, 
        'tolerance': 1e-5, 
        'leak': 1e-2, 
        'spectral_target': 0.9
    }

    projection_amplitude_out = 1
    mod = SignalingModel(
        net = sn_ppis, 
        X_in = X_in, 
        y_out = y_out,
        projection_amplitude_in = 10, 
        projection_amplitude_out = projection_amplitude_out,
        ban_list = None, 
        weight_label = weight_label, 
        source_label = source_label, 
        target_label = target_label, 
        bionet_params = bionet_params, 
        activation_function = 'MML', 
        dtype = torch.float32, device = device, seed = seed,
    )

    # -------------------- Trainer Setup -------------------- #
    n_train_cells = len(split['train_barcodes'])
    n_batches = 15

    network_noise_scale = 0.01

    train_params = {
        'max_iter': 600,
        'learning_rate': 2e-3, # max of McCauley
        'batch_size': int(np.round(n_train_cells/n_batches)),
        'noise_level': 0.01, # equivalent to network_noise_scale in scLEMBAS
        'gradient_noise_level': 1e-09, # equivalent to gradient_noise_scale in scLEMBAS
        'param_lambda_L2': 1e-7, # matched to bn_weights_lambda_L2 in scLEMBAS
    #     'output_bias_lambda_L2': 1e-7,
        'moa_lambda_L1': 1e2,
        'ligand_lambda_L2': 1e-05, # default, no longer exists in scLEMBAS
        'uniform_lambda_L2': 0,
        'uniform_min': -1/projection_amplitude_out,
        'uniform_max': 1/projection_amplitude_out,
        'spectral_loss_factor': 0,
        'n_probes_spectral': 5,
        'power_steps_spectral': 5,
        'subset_n_spectral': 5
    }

    loss_fn = torch.nn.MSELoss(reduction='mean')
    prediction_loss_fn_scaler = 100

    optimizer = torch.optim.Adam

    # -------------------- Fold-Specific Nested Trainer Function -------------------- #

    def train_signaling_model(mod,  
                              optimizer: torch.optim, 
                              loss_fn: torch.nn.modules.loss,
                              split, 
                              hyper_params: Dict[str, Union[int, float]] = None,
                              train_seed: int = None,
                             verbose: bool = True, 
                             break_nan: bool = True):
        """Modified from `LEMBAS.model.train`"""
        if not hyper_params:
            hyper_params = HYPER_PARAMS.copy()
        else:
            hyper_params = {k: v for k,v in {**HYPER_PARAMS, **hyper_params}.items() if k in HYPER_PARAMS} # give user input priority

        reset_epoch = hyper_params['max_iter'] + 1

        stats = lembas_utils.initialize_progress(hyper_params['max_iter'])

        optimizer = optimizer(mod.parameters(), lr=1, weight_decay=0)
        reset_state = optimizer.state.copy()


        # set up data objects
        X_train = mod.X_in.loc[split['train_barcodes'], :].copy()
        X_test = mod.X_in.loc[split['test_barcodes'], :].copy()

        y_train = mod.y_out.loc[split['train_barcodes'], :].copy()
        y_test = mod.y_out.loc[split['test_barcodes'], :].copy()
        X_val, y_val = None, None

        X_in = mod.df_to_tensor(mod.X_in)
        y_out = mod.df_to_tensor(mod.y_out)
        mean_loss = loss_fn(torch.mean(y_out, dim=0) * torch.ones(y_out.shape, device = y_out.device), y_out) # mean TF (across samples) loss

        X_train, X_test = mod.df_to_tensor(X_train), mod.df_to_tensor(X_test)
        y_train, y_test = mod.df_to_tensor(y_train), mod.df_to_tensor(y_test)
        train_data = ModelData(X_train.to('cpu'), y_train.to('cpu'))

        if not train_seed:
            train_seed = mod.seed

        if mod.device == 'cuda':
            pin_memory = True
        else:
            pin_memory = False

        train_dataloader = DataLoader(dataset=train_data,
                                      batch_size=hyper_params['batch_size'],
                                      # num_workers=n_cores_train,
                                      drop_last = False,
                                      pin_memory = pin_memory,
                                      shuffle=True) 
        start_time = time.time()
        # begin iteration 
        mod.signaling_network.force_sparcity()
        for e in range(hyper_params['max_iter']):
            # set learning rate
            cur_lr = lembas_utils.get_lr(e, hyper_params['max_iter'], max_height = hyper_params['learning_rate'],
                                  start_height=hyper_params['learning_rate']/10, end_height=1e-6, peak = 1000)
            optimizer.param_groups[0]['lr'] = cur_lr

            cur_loss = []
            cur_eig = []

            # iterate through batches
            if mod.seed:
                lembas_utils.set_seeds(mod.seed + e)
            for batch, (X_in_, y_out_) in enumerate(train_dataloader):
                mod.train()
                optimizer.zero_grad()

                X_in_, y_out_ = X_in_.to(mod.device), y_out_.to(mod.device)

                # forward pass
                X_full = mod.input_layer(X_in_) # transform to full network with ligand input concentrations
                lembas_utils.set_seeds(mod.seed + mod._gradient_seed_counter)
                network_noise = torch.randn(X_full.shape, device = X_full.device)
                X_full = X_full + (hyper_params['noise_level'] * cur_lr * network_noise) # randomly add noise to signaling network input, makes model more robust
                Y_full = mod.signaling_network(X_full) # train signaling network weights
                Y_hat = mod.output_layer(Y_full)

                # get prediction loss
                fit_loss = prediction_loss_fn_scaler*loss_fn(y_out_, Y_hat)

                # get regularization losses
                sign_reg = mod.signaling_network.sign_regularization(lambda_L1 = hyper_params['moa_lambda_L1']) # incorrect MoA
                ligand_reg = mod.ligand_regularization(lambda_L2 = hyper_params['ligand_lambda_L2']) # ligand biases
                stability_loss, spectral_radius = mod.signaling_network.get_SS_loss(Y_full = Y_full.detach(), spectral_loss_factor = hyper_params['spectral_loss_factor'],
                                                                                    subset_n = hyper_params['subset_n_spectral'], n_probes = hyper_params['n_probes_spectral'], 
                                                                                    power_steps = hyper_params['power_steps_spectral'])
                uniform_reg = mod.uniform_regularization(lambda_L2 = hyper_params['uniform_lambda_L2']*cur_lr, Y_full = Y_full, 
                                                         target_min = hyper_params['uniform_min'], target_max = hyper_params['uniform_max']) # uniform distribution
                param_reg = mod.L2_reg(lambda_L2 = hyper_params['param_lambda_L2'])#, 
                                      #output_bias_lambda_L2 = hyper_params['output_bias_lambda_L2']) # all model weights and signaling network biases

                total_loss = fit_loss + sign_reg + ligand_reg + param_reg + stability_loss + uniform_reg

                # gradient
                total_loss.backward()
                mod.add_gradient_noise(noise_level = hyper_params['gradient_noise_level'])
                optimizer.step()
                mod.signaling_network.force_sparcity()
                # store
                cur_eig.append(spectral_radius)
                cur_loss.append(fit_loss.item())

            stats = lembas_utils.update_progress(stats, iter = e, loss = cur_loss, eig = cur_eig, learning_rate = cur_lr, 
                                         n_sign_mismatches = mod.signaling_network.count_sign_mismatch())

            if break_nan and (e % (hyper_params['max_iter']/100) == 0):
                param_names = []
                for name, param in mod.named_parameters():
                    if torch.isnan(param).any():
                        param_names.append(name)
                if len(param_names) > 0:
                    log_error = 'NaN values found in model parameters at epoch {}'.format(e)
                    log_error += ' for layers ' + ', '.join(param_names)
                    logging.error(log_error)
                    raise ValueError('NaN values found in model parameters at epoch {}'.format(e))

            if verbose and e % 10 == 0:
                lembas_utils.print_stats(stats, iter = e)
                print(
                    f"Elapsed: {(time.time() - start_time) / 60:.2f} min",
                    flush=True,
                )

            if np.logical_and(e % reset_epoch == 0, e>0):
                optimizer.state = reset_state.copy()


        if verbose:
            mins, secs = divmod(time.time() - start_time, 60)
            print("Training ran in: {:.0f} min {:.2f} sec".format(mins, secs))

        return mod, cur_loss, cur_eig, mean_loss, stats, X_train, X_test, X_val, y_train, y_test, y_val


    # -------------------- Train Model -------------------- #
    res = train_signaling_model(
        mod = mod, 
        optimizer = optimizer, 
        loss_fn = loss_fn, 
        split = split, 
        hyper_params = train_params, 
        train_seed = seed, 
        verbose = True, 
        break_nan = True

    )
    mod, _, _, _, stats, _, _, _, _, _, _ = res
    stats = pd.DataFrame(stats)

    # 
    fn_base = os.path.join(data_path, 'processed', 'lembas_bulk_models', '{}_lembasbulk_fold{}'.format(author, fold))

    torch.save(mod.state_dict(), fn_base + '_model.pt')
    del mod
    clear_memory()
    stats.to_csv(fn_base + '_stats.csv')


# In[ ]:


n_folds = 5
for fold in range(n_folds):
    print('Bulk LEMBAS training: fold {} of {}'.format(fold, n_folds))
    train_lembas_bulk(fold = fold)

