import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

import src.config as config

import shap

from scipy.stats import spearmanr

from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression
from sklearn.base import clone

from src.preprocessing.custom_transformers import SimpleFrequencyBinner


def create_plots(df=None, graph_type="lineplot", num_cols=2, **kwargs):
    '''
    Calls a seaborn plot function based on the graph_type parameter with num_cols number of charts per line

    Parameters:
    -----------
    df (pd.DataFrame): the DataFrame to be passed to the plot function; must be None if x and y are specified
    x (array-like shape): array to be plotted on the x-axis if df=None
    y (array-like shape): array to be plotted on the y-axis if df=None
    graph_type (str): name of the Seaborn plot function
    num_cols (int): number of graphs to be printed on a given output row
    ** kwargs: any additional keyword arguments for specified seaborn plot function
    '''

    plot_function = getattr(sns, graph_type, None)

    if plot_function is None:
        raise ValueError(f'{graph_type} is not a valid seaborn plotting function')
    
    if num_cols == 1:
        plt.figure(figsize=(10,6))
        plot_function(data=df, **kwargs)

    else:
        features = df.columns
        num_rows = ((len(features)+1) // num_cols)

        fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, 3.75*num_rows))
        axes = axes.flatten()

        for i, col in enumerate(features):
            plot_function(data=df, x=col, ax=axes[i], **kwargs)

        for j in range(len(features), len(axes)):
            fig.delaxes(axes[j])


def plot_importances(model_best, model_type='linear', only_abs=True):
    if model_type == 'linear':
        regressor = model_best.named_steps['regressor']
        features = regressor.feature_names_in_
        importances = regressor.coef_

    elif model_type == 'xgbtree':
        regressor = model_best.named_steps['regressor']
        features = regressor.feature_names_in_
        importances = regressor.feature_importances_

    elif model_type == 'catboost':
        regressor = model_best.named_steps['regressor']
        features = regressor.feature_names_
        importances = regressor.feature_importances_


    importance_series = pd.Series(data=importances, index=features)

    if only_abs:
        importance_series_abs = importance_series.abs().sort_values(ascending=False).head(20)
        print('Absolute Feature Importances')
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importance_series_abs.values, 
                    y=importance_series_abs.index, 
                    hue=importance_series_abs.index, 
                    palette='pastel')
        plt.title('Absolute Feature Importances')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.show()
    else:
        print('Ascending Feature Importances')
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importance_series.sort_values(ascending=True).head(20).values,
                    y=importance_series.sort_values(ascending=True).head(20).index,
                    hue=importance_series.sort_values(ascending=True).head(20).index,
                    palette='pastel')
        plt.title('Ascending Feature Importances')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.show()

        print()
        print('Descending Feature Importances')
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importance_series.sort_values(ascending=False).head(20).values,
                    y=importance_series.sort_values(ascending=False).head(20).index,
                    hue=importance_series.sort_values(ascending=False).head(20).index,
                    palette='pastel')
        plt.title('Descending Feature Importances')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.show()




def residual_analysis(X_train, y_train, model, threshold=0.3, in_sample=True):
    if in_sample is True:
        y_pred = pd.Series(model.fit(X_train, y_train).predict(X_train),
                           name='Predicted_SalePrice',
                           index=X_train.index)
    else:
        y_pred = pd.Series(cross_val_predict(model, X_train, y_train, cv=config.cv, method='predict'),
                           name='Predicted_SalePrice',
                           index=X_train.index)
        
    y_pred_raw = np.expm1(y_pred)
    y_train_raw = np.expm1(y_train)
    
    residuals_log = y_train - y_pred
    residuals_log.name = 'log_residuals'

    plt.figure(figsize=(9, 4))
    sns.scatterplot(x=y_pred, y=residuals_log)
    plt.axhline(y=0, color='red', linewidth=2)
    plt.title('y_pred_log vs residuals_log')
    plt.xlabel('y_pred_log')
    plt.ylabel('residuals_log')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 4))
    sns.scatterplot(x=y_train, y=residuals_log)
    plt.axhline(y=0, color='red', linewidth=2)
    plt.title('y_train_log vs residuals_log')
    plt.xlabel('y_train_log')
    plt.ylabel('residuals_log')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9,4))
    sns.histplot(residuals_log)
    plt.title('Histogram of residuals_log_transformed')
    plt.tight_layout()
    plt.show()

    print(pd.DataFrame(residuals_log).skew())
    print()


    df_residuals = pd.DataFrame({'Id': X_train['Id'],
                                 'actual_price': np.ravel(y_train_raw),
                                 'predicted_price': np.ravel(y_pred_raw).round(),
                                 'residuals_log': residuals_log,
                                 'predicted_price_log': y_pred
                               })


    df_outliers = df_residuals[abs(df_residuals['residuals_log']) >= threshold].sort_values(by='residuals_log')

    print(f'number of residual outlier instances by absolute threshold: {len(df_outliers)}')
    display(df_outliers.sort_values(by='residuals_log'))
    print()

    print("Residuals of Instances with 10 Lowest Label Prices")
    display(df_residuals.sort_values(by='actual_price', ascending=True).head(10))
    print(f"Average residuals of instances with 15 lowest label prices: {df_residuals.sort_values(by='actual_price', ascending=True).head(15)['residuals_log'].mean()}")
    print()

    print("Residuals of Instances with 10 Highest Label Prices")
    display(df_residuals.sort_values(by='actual_price', ascending=False).head(10))
    print(f"Average residuals of instances with 15 highest label prices: {df_residuals.sort_values(by='actual_price', ascending=False).head(15)['residuals_log'].mean()}")

    return df_residuals, df_outliers


def linear_contributions_analysis(X_train, y_train, model_pipeline, cv=config.cv):

    oof_preds_raw = np.zeros(len(X_train))
    raw_contributions_list = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_fold_train = y_train.iloc[train_idx]

        fitted_model = clone(model_pipeline).fit(X_fold_train, y_fold_train)
        oof_preds_raw_val = fitted_model.predict(X_fold_val)
        oof_preds_raw[val_idx] = oof_preds_raw_val

        X_val_processed = fitted_model.named_steps['preprocessing'].transform(X_fold_val)

        regressor = fitted_model.named_steps['regressor']
        feature_names = X_val_processed.columns
        true_val_index = X_fold_val.index
        X_val_processed_df = pd.DataFrame(X_val_processed, index=true_val_index, columns=feature_names)

        coefs = pd.Series(regressor.coef_, index=feature_names)
        intercept = regressor.intercept_

        df_contributions_val = X_val_processed_df.mul(coefs, axis=1)
        df_contributions_val['intercept'] = intercept
        raw_contributions_list.append(df_contributions_val)

    raw_contributions_df = pd.concat(raw_contributions_list).reindex(X_train.index)
    
    oof_preds_series = raw_contributions_df.sum(axis=1)
    oof_preds_series.name = 'OOF_Prediction'

    total_feature_contribution = oof_preds_series - raw_contributions_df['intercept']
    feature_contributions_only = raw_contributions_df.drop(columns=['intercept'])

    epsilon = 1e-10
    total_feature_contribution_safe = total_feature_contribution.replace(0, epsilon)

    share_of_deviation_df = feature_contributions_only.div(total_feature_contribution_safe, axis=0)
    share_of_deviation_df.columns = [f'{col}_Share' for col in share_of_deviation_df.columns]
    share_of_deviation_df = share_of_deviation_df * 100

    residuals_log = y_train - oof_preds_series
    residuals_log.name = 'OOF_Residuals'

    oof_preds_raw_series = pd.Series(oof_preds_raw, index=X_train.index, name='OOF_Raw_Prediction')
    
    return oof_preds_raw_series, oof_preds_series, residuals_log, raw_contributions_df, share_of_deviation_df
        


def shap_oof_analysis(X_train, y_train, model_pipeline, cv=config.cv):
    oof_preds = np.zeros(len(X_train))
    oof_shap_values = np.zeros(X_train.shape)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_fold_train = y_train.iloc[train_idx]

        fitted_model = clone(model_pipeline).fit(X_fold_train, y_fold_train)
        oof_preds[val_idx] = fitted_model.predict(X_fold_val)

        X_val_processed = fitted_model.named_steps['preprocessing'].transform(X_fold_val)
        regressor = fitted_model.named_steps['transform_regressor'].regressor_

        explainer = shap.TreeExplainer(regressor)

        shap_vals_val = explainer.shap_values(X_val_processed)
        oof_shap_values[val_idx] = shap_vals_val
    
    return oof_shap_values



def residual_analysis_(X_train, y_train, regressor, calibrator=None, threshold=None, ensemble=False):
    """
    Simple residual analysis for a fitted VotingRegressor.
    - Computes residuals in log1p space (RMSLE-consistent).
    - Optional linear calibrator (fit previously on log oof preds -> log true).
    - Plots: residuals vs log-pred, histogram of residuals, histogram of log target.
    - Returns (df_residuals, df_outliers).

    Assumes:
      - voting_regressor.predict(X) returns predictions in original price space.
      - X_train has an 'Id' column for reporting (like Ames).
    """

    epsilon = 1e-10

    # 1) Actuals in log space
    y_true = pd.Series(y_train, index=y_train.index)
    y_true_log = pd.Series(np.log1p(np.maximum(epsilon, y_true)),
                           name='Actual_Price_Log', index=y_train.index)

    # 2) Blend predictions (original space) -> log space
    y_pred = pd.Series(regressor.predict(X_train), name='SalePrice', index=y_train.index)

    if calibrator is not None:
        z_pred = np.log1p(np.maximum(epsilon, y_pred.values)).reshape(-1, 1)
        z_pred_cal = calibrator.predict(z_pred)
        y_pred = pd.Series(np.expm1(z_pred_cal).ravel(), name='SalePrice', index=y_train.index)

    y_pred_log = pd.Series(np.log1p(np.maximum(epsilon, y_pred)),
                           name='Predicted_Price_Log', index=y_train.index)

    # 3) Residuals (log space)
    residuals_log = y_true_log - y_pred_log
    residuals_log.name = 'residuals_log'

    # 4) Plots
    plt.figure(figsize=(9, 4))
    sns.scatterplot(x=y_pred_log, y=residuals_log)
    plt.axhline(y=0, color='red', linewidth=2)
    plt.title('y_pred_log vs residuals_log')
    plt.xlabel('y_pred_log')
    plt.ylabel('residuals_log')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 4))
    sns.histplot(residuals_log)
    plt.title('Histogram of residuals_log')
    plt.tight_layout()
    plt.show()

    print(pd.DataFrame(residuals_log).skew())
    print()

    plt.figure(figsize=(9, 4))
    sns.histplot(y_true_log)
    plt.title('Histogram of log1p(Actual Price)')
    plt.tight_layout()
    plt.show()

    # 5) Tables
    df_residuals = pd.DataFrame({
        'house_id': X_train['Id'],
        'actual_price': y_true,
        'predicted_price': y_pred.round(),
        'residuals_log': residuals_log,
        'predicted_price_log': y_pred_log
    })

    if threshold is not None:
        df_outliers = df_residuals[residuals_log.abs() >= threshold]
    else:
        df_outliers = df_residuals.iloc[0:0].copy()

    print(f'number of residual outlier instances by absolute threshold: {len(df_outliers)}')
    return df_residuals, df_outliers



def plot_learning_curve(train_scores, test_scores, train_sizes):
    train_scores_mean = -np.mean(train_scores, axis=1)
    test_scores_mean = -np.mean(test_scores, axis=1)

    plt.figure(figsize=(9, 5))
    plt.plot(train_sizes, train_scores_mean, 'o-', color='r', label='Training RMSLE')
    plt.plot(train_sizes, test_scores_mean, 'o-', color='b', label='Cross-Validation RMSLE')
    plt.xlabel('Number of Training Instances')
    plt.ylabel('RMSLE')
    plt.title('Learning Curve')
    plt.legend(loc='best')
    plt.grid()
    plt.tight_layout()
    plt.show()



def compare_outlier_neighbors(X_train, X_train_processed, outlier_indices, df_residuals, features_to_check, n_neighbors=5):
    neighbors = NearestNeighbors(n_neighbors=n_neighbors + 1)
    neighbors.fit(X_train_processed)

    for index in outlier_indices:
        distances, indices = neighbors.kneighbors(X_train_processed.loc[X_train_processed.index == index])
        neighbor_indices = indices[0][1:]

        print(f'outlier id: {index}')
        print(f'neighbor indices: {neighbor_indices}')

        print('residuals table')
        display(df_residuals[(df_residuals.index == index) | (df_residuals.index.isin(neighbor_indices))])

        print('raw table')
        display(X_train.loc[(X_train.index == index) | (X_train.index.isin(neighbor_indices)), features_to_check])

        print()
        print()



def define_sample_weights(y_train, multiplier=2):
    low_threshold = np.percentile(y_train, 1)
    high_threshold = np.percentile(y_train, 99)
    sample_weights = np.ones_like(y_train, dtype=float)
    sample_weights[y_train <= low_threshold] = multiplier
    sample_weights[y_train >= high_threshold] = multiplier

    return sample_weights



def error_corr(y_test, model_a, model_b, X_test):
    err_a = model_a.predict(X_test) - y_test
    err_b = model_b.predict(X_test) - y_test
    return np.corrcoef(err_a, err_b)[0, 1]



def oof_log_preds(model, X_train, y_train):
    # return log transformed out-of-fold predictions
    y_pred_oof = cross_val_predict(model, X_train, y_train, cv=config.cv, method='predict')
    z_pred_oof = np.log1p(y_pred_oof)

    return z_pred_oof