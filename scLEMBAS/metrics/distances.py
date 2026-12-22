"""Distance-based metrics"""

from typing import Literal

import pandas as pd
import scanpy as sc
import numpy as np
import anndata

import sklearn
from sklearn.metrics import root_mean_squared_error
from scipy import stats

from .. import utilities as utils
from .. import latent_separation as ls

from geomloss import SamplesLoss
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"


def _transform_profiles(y, embedding_model):
    if embedding_model is not None:
        if hasattr(embedding_model, 'transform'):
            y = pd.DataFrame(embedding_model.transform(y.values), index = y.index)
        elif isinstance(embedding_model, dict) and isinstance(embedding_model.get('adata_pca'), anndata.AnnData):
            y = ls.project_to_pca(y, embedding_model['adata_pca'])
        else:
            raise TypeError('embedding_model must provide .transform or contain an AnnData PCA model.')
    return y


def psuedobulk_adata(adata, groupby_col, embedding_model = None):
    """Pseudobulk AnnData `.X` by the mean within each `groupby_col` label.

    Return a DataFrame with one row per label. If supplied, apply the embedding
    to the pseudobulk means.
    """
    y = adata.to_df()
    y[groupby_col] = adata.obs[groupby_col]
    y = y.groupby(groupby_col, observed = True).mean()
    return _transform_profiles(y, embedding_model)


def _check_feature_weights(feature_weights, embedding_model):
    if embedding_model is not None and feature_weights is not None:
        raise ValueError('feature_weights apply only in full feature space. Set embedding_model or feature_weights, not both.')


def _profile_frame(y):
    if isinstance(y, pd.DataFrame):
        return y
    if isinstance(y, pd.Series):
        return y.to_frame().T

    values = np.asarray(y, dtype = float)
    if values.ndim not in (1, 2):
        raise ValueError('Profiles must be one- or two-dimensional.')
    return pd.DataFrame(np.atleast_2d(values))


def _align_profile_labels(y, index, columns):
    if (
        not y.index.is_unique or not y.columns.is_unique
        or not index.is_unique or not columns.is_unique
        or not index.isin(y.index).all() or not columns.isin(y.columns).all()
    ):
        raise ValueError('Profile or weight labels do not match the sample and feature labels.')
    return y.loc[index, columns]


def _prepare_profiles(y_actual, y_predicted, feature_weights, embedding_model, error_type, dtype = float):
    _check_feature_weights(feature_weights, embedding_model)
    if error_type not in ('per_sample', 'per_feature'):
        raise ValueError("error_type must be 'per_sample' or 'per_feature'.")

    actual_is_labeled = isinstance(y_actual, (pd.Series, pd.DataFrame))
    predicted_is_labeled = isinstance(y_predicted, (pd.Series, pd.DataFrame))
    actual = _profile_frame(y_actual)
    predicted = _profile_frame(y_predicted)
    if actual.shape != predicted.shape or not actual.size:
        raise ValueError('Actual and predicted profiles must have the same nonempty shape.')
    if actual_is_labeled and predicted_is_labeled:
        # A Series describes one profile, so its name is not used to match rows.
        if isinstance(y_actual, pd.Series) or isinstance(y_predicted, pd.Series):
            predicted = predicted.set_axis(actual.index)
        predicted = _align_profile_labels(predicted, actual.index, actual.columns)
    elif actual_is_labeled:
        predicted = predicted.set_axis(actual.index).set_axis(actual.columns, axis = 1)
    elif predicted_is_labeled:
        actual = actual.set_axis(predicted.index).set_axis(predicted.columns, axis = 1)

    actual = _transform_profiles(actual, embedding_model)
    predicted = _transform_profiles(predicted, embedding_model)
    weights = None
    if feature_weights is not None:
        has_labels = actual_is_labeled or predicted_is_labeled
        if has_labels and isinstance(feature_weights, pd.Series):
            if not feature_weights.index.is_unique or not actual.columns.isin(feature_weights.index).all():
                raise ValueError('Feature weights must match the feature labels.')
            feature_weights = feature_weights.loc[actual.columns]
        elif has_labels and isinstance(feature_weights, pd.DataFrame):
            feature_weights = _align_profile_labels(feature_weights, actual.index, actual.columns)

        weights = np.asarray(feature_weights, dtype = float)
        if weights.shape not in ((actual.shape[1],), actual.shape):
            raise ValueError('Pass one weight per feature or a weight matrix with the same shape as the profiles.')
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('Feature weights must be finite and nonnegative.')
        weights = np.broadcast_to(weights, actual.shape)

    if error_type == 'per_feature':
        if weights is not None:
            weights = weights.T
        return actual.to_numpy(dtype = dtype).T, predicted.to_numpy(dtype = dtype).T, weights, actual.columns
    return actual.to_numpy(dtype = dtype), predicted.to_numpy(dtype = dtype), weights, actual.index


def _weighted_mean(values, weights, keepdims = False):
    if weights is None:
        return np.mean(values, axis = 1, keepdims = keepdims)

    # Zero weights exclude the feature, including when its value is missing.
    weighted = np.multiply(values, weights, out = np.zeros_like(values), where = weights > 0)
    totals = weights.sum(axis = 1, keepdims = keepdims)
    return np.divide(weighted.sum(axis = 1, keepdims = keepdims), totals,
                     out = np.full(totals.shape, np.nan), where = totals > 0)


def _center_profiles(values, weights):
    if weights is None:
        first = values[:, :1]
    else:
        first = values[np.arange(len(values)), (weights > 0).argmax(axis = 1)][:, None]
    # Subtract a supported feature first to keep constants exactly centered.
    shifted = values - first
    return shifted - _weighted_mean(shifted, weights, keepdims = True)


def _summarize_profiles(values, index, weights, error_type, return_mean):
    if not return_mean:
        return pd.Series(values, index = index)
    if weights is not None and error_type == 'per_feature':
        totals = weights.sum(axis = 1)
        has_weight = totals > 0
        return np.average(values[has_weight], weights = totals[has_weight]) if has_weight.any() else np.nan
    return np.mean(values)


def get_MSE(y_actual, y_predicted, feature_weights = None,
            error_type: Literal['per_sample', 'per_feature'] = 'per_sample',
            embedding_model = None, return_mean: bool = True):
    """Calculate mean squared error on corresponding profiles.

    Parameters
    ----------
    y_actual, y_predicted : array_like or pandas.DataFrame
        Observed and predicted values with samples in rows and features in
        columns. A one-dimensional input represents a single sample.
    feature_weights : array_like, pandas.Series or pandas.DataFrame, optional
        Nonnegative weights shared by all samples or specified separately for
        each sample. A Series uses feature labels and a DataFrame uses both
        sample and feature labels. Weights of zero exclude values.
    error_type : {'per_sample', 'per_feature'}, optional
        Axis to report scores on. Per-sample scores reduce across features.
        Per-feature scores reduce across samples.
    embedding_model : object, optional
        Projection for unweighted inputs, applied to both profile matrices.
    return_mean : bool, optional
        Return a scalar or a Series indexed by sample or feature. The scalar
        averages samples equally in per-sample mode and uses feature weight
        totals in weighted per-feature mode.
    """
    actual, predicted, weights, index = _prepare_profiles(
        y_actual, y_predicted, feature_weights, embedding_model, error_type)
    mse = _weighted_mean((actual - predicted) ** 2, weights)
    return _summarize_profiles(mse, index, weights, error_type, return_mean)


def get_profile_correlation(y_actual, y_predicted, feature_weights = None,
                            error_type: Literal['per_sample', 'per_feature'] = 'per_sample',
                            embedding_model = None, return_mean: bool = True,
                            return_r2: bool = False):
    """Score corresponding profiles by Pearson correlation or coefficient of determination.

    Parameters
    ----------
    y_actual, y_predicted : array_like or pandas.DataFrame
        Observed and predicted profiles with columns in feature space. Pass
        control-subtracted profiles for a delta score.
    feature_weights : array_like, pandas.Series or pandas.DataFrame, optional
        Weights shared by all samples or specified per sample, as in `get_MSE`.
    error_type : {'per_sample', 'per_feature'}, optional
        Return a score per sample or per feature before averaging.
    embedding_model : object, optional
        Projection for unweighted profiles.
    return_mean : bool, optional
        Return the average or the indexed individual scores.
    return_r2 : bool, optional
        Use one minus squared prediction error divided by the variance of the
        observed profile, both with the same weights. The default is Pearson
        correlation. Scores with zero denominator are undefined.
    """
    dtype = float if return_r2 or feature_weights is not None else None
    actual, predicted, weights, index = _prepare_profiles(
        y_actual, y_predicted, feature_weights, embedding_model, error_type, dtype = dtype)

    if return_r2 or weights is not None:
        actual_centered = _center_profiles(actual, weights)
        actual_var = _weighted_mean(actual_centered ** 2, weights)
        if return_r2:
            numerator = _weighted_mean((actual - predicted) ** 2, weights)
            denominator = actual_var
        else:
            predicted_centered = _center_profiles(predicted, weights)
            predicted_var = _weighted_mean(predicted_centered ** 2, weights)
            numerator = _weighted_mean(actual_centered * predicted_centered, weights)
            denominator = np.sqrt(actual_var * predicted_var)

        scores = np.divide(numerator, denominator, out = np.full(numerator.shape, np.nan),
                           where = denominator > 0)
        scores = 1 - scores if return_r2 else np.clip(scores, -1, 1)
    elif actual.shape[1] < 2:
        scores = np.full(len(index), np.nan)
    else:
        scores = np.array([stats.pearsonr(a, b)[0] for a, b in zip(actual, predicted)])

    return _summarize_profiles(scores, index, weights, error_type, return_mean)


def get_rmse(tf_adata_actual,
             tf_adata_predicted, groupby_col,
             error_type: Literal['per_sample', 'per_feature'] = 'per_sample',
             embedding_model = None,
             return_mean: bool = True,
             feature_weights = None
            ):
    """Calculate RMSE after pseudobulking observed and predicted AnnData.

    Parameters
    ----------
    tf_adata_actual, tf_adata_predicted : anndata.AnnData
        Observed and predicted values in `.X`.
    groupby_col : str
        Column in `.obs` used to form pseudobulk profiles.
    error_type : {'per_sample', 'per_feature'}, optional
        Calculate one RMSE per pseudobulk group or per feature.
    embedding_model : object, optional
        Projection for unweighted pseudobulk profiles.
    return_mean : bool, optional
        Return the mean or an indexed Series of individual RMSE values.
    feature_weights : array_like, pandas.Series or pandas.DataFrame, optional
        Shared or group-specific weights as in `get_MSE`. Take the root of
        each weighted MSE before averaging RMSE values.
    """
    _check_feature_weights(feature_weights, embedding_model)
    y_pred = psuedobulk_adata(adata = tf_adata_predicted, groupby_col = groupby_col, embedding_model = embedding_model)
    y_actual = psuedobulk_adata(adata = tf_adata_actual, groupby_col = groupby_col, embedding_model = embedding_model)
    y_actual = y_actual.loc[y_pred.index, y_pred.columns] # filter for conditions present in predicted

    if feature_weights is not None:
        actual, predicted, weights, index = _prepare_profiles(
            y_actual, y_pred, feature_weights, None, error_type)
        rmse = np.sqrt(_weighted_mean((actual - predicted) ** 2, weights))
        return _summarize_profiles(rmse, index, weights, error_type, return_mean)

    if error_type == 'per_sample': # sklearn averages across features by default
        y_actual = y_actual.T
        y_pred = y_pred.T
    if not return_mean:
        loss = root_mean_squared_error(y_actual, y_pred, multioutput = 'raw_values')
        return pd.Series(loss, index = y_pred.columns)
    return root_mean_squared_error(y_actual, y_pred, multioutput = 'uniform_average')


def get_pearson(tf_adata_actual,
                tf_adata_predicted,
                groupby_col,
                error_type: Literal['per_sample', 'per_feature'] = 'per_sample',
                embedding_model = None,
                return_mean: bool = True,
                feature_weights = None,
                return_r2: bool = False
               ):
    """Calculate Pearson correlation or R² on pseudobulk profiles.

    Parameters
    ----------
    tf_adata_actual, tf_adata_predicted : anndata.AnnData
        Observed and predicted data.
    groupby_col : str
        Column in `.obs` used to pseudobulk cells.
    error_type : {'per_sample', 'per_feature'}, optional
        Score across features for each group or across groups for each feature.
    embedding_model : object, optional
        Projection for unweighted pseudobulk profiles.
    return_mean : bool, optional
        Return the mean or an indexed Series of individual scores.
    feature_weights : array_like, pandas.Series or pandas.DataFrame, optional
        Shared or group-specific feature weights, as in `get_MSE`.
    return_r2 : bool, optional
        Calculate the coefficient of determination in place of Pearson correlation.
    """
    _check_feature_weights(feature_weights, embedding_model)
    y_pred = psuedobulk_adata(adata = tf_adata_predicted, groupby_col = groupby_col, embedding_model = embedding_model)
    y_actual = psuedobulk_adata(adata = tf_adata_actual, groupby_col = groupby_col, embedding_model = embedding_model)
    y_actual = y_actual.loc[y_pred.index, y_pred.columns] # filter for conditions present in predicted

    return get_profile_correlation(y_actual, y_pred, feature_weights = feature_weights,
                                   error_type = error_type, return_mean = return_mean, return_r2 = return_r2)


def get_pearson_delta(tf_adata_actual,
                      tf_adata_predicted,
                      groupby_col: str,
                      groupby_type: Literal['perturbation', 'condition'],
                      ctrl_pert: str,
                      error_type: Literal['per_sample', 'per_feature'] = 'per_sample',
                      embedding_model = None,
                      return_mean: bool = True,
                      feature_weights = None,
                      return_r2: bool = False
                     ):
    """Calculate Pearson delta or delta R² on control-referenced pseudobulks.

    Parameters
    ----------
    tf_adata_actual, tf_adata_predicted : anndata.AnnData
        Observed cells including the untreated reference, and predicted cells.
    groupby_col : str
        Column in `.obs` used to pseudobulk cells.
    groupby_type : {'perturbation', 'condition'}
        Use a pooled control for perturbations or match the context for
        condition labels of the form `context^perturbation`.
    ctrl_pert : str
        Label of the untreated perturbation.
    error_type : {'per_sample', 'per_feature'}, optional
        Score across features for each group or across groups for each feature.
    embedding_model : object, optional
        Projection for unweighted pseudobulk profiles.
    return_mean : bool, optional
        Return the mean or an indexed Series of individual scores.
    feature_weights : array_like, pandas.Series or pandas.DataFrame, optional
        Shared or group-specific feature weights, as in `get_MSE`.
    return_r2 : bool, optional
        Calculate R² on the delta profiles, including weighted delta R² when
        weights are provided. The default is Pearson delta.
    """
    _check_feature_weights(feature_weights, embedding_model)
    y_pred = psuedobulk_adata(adata = tf_adata_predicted, groupby_col = groupby_col, embedding_model = embedding_model)
    y_actual = psuedobulk_adata(adata = tf_adata_actual, groupby_col = groupby_col, embedding_model = embedding_model)

    if groupby_type == 'perturbation':
        assert ctrl_pert not in y_pred.index, 'PearsonDelta needs a control reference'
        y_control = y_actual.loc[ctrl_pert, y_pred.columns]
    elif groupby_type == 'condition':
        test_categories = [cond.split('^')[0] for cond in y_pred.index]
        assert ctrl_pert not in [cond.split('^')[1] for cond in y_pred.index], 'PearsonDelta needs a control reference'
        y_control = y_actual.loc[['{}^{}'.format(cat, ctrl_pert) for cat in test_categories], y_pred.columns]
    else:
        raise ValueError("groupby_type must be 'perturbation' or 'condition'.")

    y_actual = y_actual.loc[y_pred.index, y_pred.columns] # filter for conditions present in predicted
    control = y_control.to_numpy()
    actual_delta = pd.DataFrame(np.subtract(y_actual.to_numpy(), control),
                                index = y_actual.index, columns = y_actual.columns)
    pred_delta = pd.DataFrame(np.subtract(y_pred.to_numpy(), control),
                              index = y_pred.index, columns = y_pred.columns)

    return get_profile_correlation(actual_delta, pred_delta, feature_weights = feature_weights,
                                   error_type = error_type, return_mean = return_mean, return_r2 = return_r2)


def get_EMD_loss(tf_adata_actual, tf_adata_predicted, 
                 groupby_col: str = 'condition', 
                 latent_models: dict = None, 
                 device = device):
    """Calculates the Earth Mover's Distance between predicted and actual data. 


    Parameters
    ----------
    tf_adata_actual : 
        the actual data
    tf_adata_predicted : 
        the predicted data
    groupby_col : str, optional
        if not None, will calculate EMD loss per categorical label in `groupby_col` of `tf_adata_predicted.obs`
         will average across `groupby_col` for the total loss (rather than simply summing), so that it does not change with 
    with the number of labels 
    latent_models : dict, optional
        by default None
        if not None, this is a dictionary mapping each label in `groupby_col` to a fit model 
        with a `.transform` attribute which will be used to transform the full feature space to a latent space to run the calculations on 
    device : 
        torch device to run computation on
    """

    loss_fn = SamplesLoss("sinkhorn", p=2, blur=0.05).to(device)
    loss = {}
    
    if groupby_col is None:
        raise ValueError('Currently this code is only written to calculate loss per label in `groupby_col`')
    
    conds = tf_adata_predicted.obs[groupby_col].unique()
    if latent_models is not None:
        assert len(set(conds).difference(latent_models)) == 0, 'A latent model must be specificed for *each* label in {}'.format(groupby_col)
    
    for cond in conds:
        y_predicted = tf_adata_predicted[tf_adata_predicted.obs[groupby_col] == cond, ].to_df().values
        y_actual = tf_adata_actual[tf_adata_actual.obs[groupby_col] == cond, ].to_df().values
        
        if latent_models is not None:
            y_predicted = latent_models[cond].transform(y_predicted)
            y_actual = latent_models[cond].transform(y_actual)
        
        y_predicted = torch.tensor(y_predicted).to(device)
        y_actual = torch.tensor(y_actual).to(device)
        
        loss[cond] = loss_fn(y_predicted, y_actual)
        utils.clear_memory()
    loss['Mean EMD Loss'] = sum(loss.values())/len(loss) # averaged across condition to not scale with n_conditions
    
    
    return {k: float(v.cpu().numpy()) for k,v in loss.items()}

def rmse(u, v):
    return np.sqrt(np.mean((u - v) ** 2))

def rank_score(
    tf_adata_actual, 
    tf_adata_predicted, 
    pert_col: str, 
    distance_metric: str = 'manhattan', 
    latent_model = None,
#     method: Literal['perturbench', 'virtual_cell_challenge'] = 'virtual_cell_challenge',
    **kwargs
):
    """Average perturbation rank score for a set of predicted perturbations, as described in Perturbench (https://arxiv.org/html/2408.10609v3)
    
    The rank metric falls between [0,1]. 1 indicates a perfect score, and 0.5 is the expected score of a random prediction. 
    
    Note, Perturbench normalizes to the number of *predicted* perturbations, so we do not include all perturbations in the dataset
    set (as contained in tf_adata_actual), but rather limit to those in the tf_adata_predicted 
    (e.g., likely only include test data rather than train + test): "For a given observed perturbation, 
    how close the model prediction is to the observation, compared to predictions made for other perturbations."

    Parameters
    ----------
    tf_adata_actual : _type_
        AnnData object containing actual data
    tf_adata_predicted : _type_
        AnnData object containing actual data
    pert_col : _type_
        column in `tf_adata_predicted.obs` containing perturbation information
    distance_metric : str, optional
        how to calculate the distance between psuedobulked perturbations, by default 'manhattan' (as in virtual cel challenge)
        options include any metric included in available to sklearn.metrics.pairwise_distances as well as rmse
    method : str, optional
        DEPRECATED: only difference is whether individual rank denominator is subtracted by 1
        whether to use the scoring based on the description in PerturBench (https://arxiv.org/html/2408.10609v3)
        or Virtual Cell Challenge (https://virtualcellchallenge.org/evaluation). Should be very similar.
    latent_model : 
        by default None
        if not None, this will map the feature space to the latent space using this model by calling the `.transform` method 
    **kwargs
        key word arguments to pass to `sklearn.metrics.pairwise_distances`
        
        
    Returns
    ----------
    rank_score_average : float
        The rank score averaged across modelled perturbations
    rank_scores : dict
        A dictionary mapping the rank score of each modelled perturbation
    """

    pred_pert_mask = tf_adata_actual.obs[pert_col].isin(tf_adata_predicted.obs[pert_col])
    tf_adata_actual = tf_adata_actual[pred_pert_mask, :].copy()

    n_pert_predicted = tf_adata_predicted.obs[pert_col].nunique()
    if tf_adata_actual.obs[pert_col].nunique() != n_pert_predicted:
        raise ValueError('Not all perturbations present in actual data')

    psuedobulked_perts_actual = sc.get.aggregate(tf_adata_actual, by = pert_col, axis = 0, func = 'mean')
    psuedobulked_perts_predicted = sc.get.aggregate(tf_adata_predicted, by = pert_col, axis = 0, func = 'mean')

    if latent_model is None:
        X_actual = psuedobulked_perts_actual.layers['mean']
        X_predicted = psuedobulked_perts_predicted.layers['mean']
    else:
        X_actual = latent_model.transform(psuedobulked_perts_actual.layers['mean'])
        X_predicted = latent_model.transform(psuedobulked_perts_predicted.layers['mean'])

    # get pairwise distances as in virtual cell challenge
    if distance_metric == 'rmse':
        raise ValueError("Consider whether this should be the `sklearn.metrics.root_mean_squared_error` (mean per sample) or `rmse` (global rmse) function")
        distance_metric = rmse
    
    distances = sklearn.metrics.pairwise_distances(
        X_actual,
        X_predicted,
        metric=distance_metric, 
    #     **kwargs
    )


    distances = pd.DataFrame(distances, 
                 index = psuedobulked_perts_actual.obs_names, 
                 columns = psuedobulked_perts_predicted.obs_names)

    rank_scores = {}
    for pred_pert in distances.columns:
        corresponding_distance = distances.loc[pred_pert, pred_pert] # self distance

        all_distances = distances.loc[pred_pert, :] # compare to all other predictions
        pred_mask = (all_distances.index != pred_pert) # exclude self
        rank = (all_distances[pred_mask] <= corresponding_distance).sum()

        rank /= (n_pert_predicted - 1) # since excluding self

        rank_scores[pred_pert] = 1 - rank 

    rank_score_average = sum(rank_scores.values())/len(rank_scores)
    
    return rank_score_average, rank_scores