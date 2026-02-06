import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import pandas as pd
import numpy as np

from src import config
import sklearn
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler, PowerTransformer, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor, VotingRegressor

from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from src.preprocessing.custom_transformers import CustomImputer, CustomLotFrontageImputer, CustomAgeTransformer, CustomPorchTransformer
from src.preprocessing.custom_transformers import CustomBathroomTransformer, CustomFeatureInteractions, CustomSpaceTransformer
from src.preprocessing.custom_transformers import FeatureDropper, FeatureDropper_, DataCleaner, CustomWoodDeckTransformer
from src.preprocessing.custom_transformers import GrLivAreaHingeTransformer
from src.preprocessing.custom_transformers import CastCategoricals, CustomOneHotEncoder, RareCategoryGrouper

sklearn.set_config(transform_output='pandas')

# ------------------------
# Preprocessing ColumnTransformers
# ------------------------
def build_null_preprocessor():
    null_preprocessor = ColumnTransformer([
        ('impute_custom', CustomImputer(**config.features_custom_imputer), config.features_custom_nulls),
        ('impute_custom_lotfrontage', CustomLotFrontageImputer(**config.features_lot_imputer), list(config.features_lot_imputer.values())),
        ('impute_remainder_num', SimpleImputer(strategy='median', keep_empty_features=True), config.features_num_remainder),
        ('impute_remainder_cat', SimpleImputer(strategy='most_frequent', keep_empty_features=True), config.features_cat_remainder)
    ], remainder='passthrough', verbose_feature_names_out=False)

    return null_preprocessor


def build_feature_engineer_preprocessor():
    feature_engineer_preprocessor = ColumnTransformer([
        ('age_features', CustomAgeTransformer(**config.features_engineering_age), config.features_time),
        ('porch_features', CustomPorchTransformer(**config.features_engineering_porch), config.features_engineering_porch['porch_features']),
        ('space_features', CustomSpaceTransformer(), ['TotalBsmtSF', 'BsmtUnfSF', 'GrLivArea', 'LowQualFinSF']), 
        ('wooddeck', CustomWoodDeckTransformer(), ['WoodDeckSF']),
        ('bathroom_features', CustomBathroomTransformer(), config.features_engineering_bathroom['bathroom_features'])
    ], remainder='passthrough', verbose_feature_names_out=False)

    return feature_engineer_preprocessor


def build_feature_engineer_preprocessor_():
    feature_engineer_preprocessor = ColumnTransformer([
        ('age_features', CustomAgeTransformer(**config.features_engineering_age), config.features_time),
        ('porch_features', CustomPorchTransformer(**config.features_engineering_porch), config.features_engineering_porch['porch_features']),
        ('space_features', CustomSpaceTransformer(model_type='tree'), ['TotalBsmtSF', 'BsmtUnfSF', 'GrLivArea', 'LowQualFinSF', 'BsmtFinSF1', 'BsmtFinSF2']), 
        ('wooddeck', CustomWoodDeckTransformer(), ['WoodDeckSF']),
        ('bathroom_features', CustomBathroomTransformer(), config.features_engineering_bathroom['bathroom_features'])
    ], remainder='passthrough', verbose_feature_names_out=False)

    return feature_engineer_preprocessor


def build_categorical_encoding_preprocessor(model_type='linear'):
    if model_type == 'linear':
        categorical_encoding_preprocessor = ColumnTransformer([
            ('target_enc', TargetEncoder(target_type='continuous', random_state=config.seed), config.features_target_enc),
            ('ordinal', OrdinalEncoder(categories=config.features_ordinal_order), config.ordinal_categories_cat)
            #('onehot_top2', OneHotEncoder(handle_unknown='infrequent_if_exist', max_categories=3, drop='first', sparse_output=False), config.features_oh_enc_top2),
            #('onehot_all', OneHotEncoder(handle_unknown='ignore', drop=None, sparse_output=False), config.features_oh_enc_all)
        ], remainder='passthrough', verbose_feature_names_out=False)

    elif model_type == 'xgbtree':
        categorical_encoding_preprocessor = ColumnTransformer([
            ('target_enc', TargetEncoder(target_type='continuous', random_state=config.seed), config.features_target_enc),
            ('ordinal', OrdinalEncoder(categories=config.features_ordinal_order), config.ordinal_categories_cat) 
        ], remainder='passthrough', verbose_feature_names_out=False)

    elif model_type == 'catboost':
        categorical_encoding_preprocessor = ColumnTransformer([
            #('target_enc', TargetEncoder(target_type='continuous', random_state=config.seed), config.features_target_enc_catboost),
            ('ordinal', OrdinalEncoder(categories=config.features_ordinal_order_catboost), config.ordinal_categories_cat_catboost),
            ('onehot_all', OneHotEncoder(handle_unknown='ignore', drop=None, sparse_output=False), config.features_oh_enc_all)
        ], remainder='passthrough', verbose_feature_names_out=False)

    elif model_type == 'rf':
        categorical_encoding_preprocessor = ColumnTransformer([
            #('target_enc', TargetEncoder(target_type='continuous', random_state=config.seed), config.features_target_enc_catboost),
            ('ordinal', OrdinalEncoder(categories=config.features_ordinal_order_catboost), config.ordinal_categories_cat),
            ('onehot_all', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False), config.features_target_enc)
        ], remainder='passthrough', verbose_feature_names_out=False)

    
    return categorical_encoding_preprocessor


def build_polynomials_preprocessor():
    polynomials_preprocessor = ColumnTransformer([
        ('polynomial_features', PolynomialFeatures(degree=2, include_bias=False, interaction_only=False), config.features_poly)
    ], remainder='passthrough', verbose_feature_names_out=False)

    return polynomials_preprocessor


def build_powertransformer_preprocessor():
    numerical_transform_preprocessor = ColumnTransformer([
        ('skewed_transform', PowerTransformer(method='yeo-johnson', standardize=False), config.features_to_transform)
    ], remainder='passthrough', verbose_feature_names_out=False)

    return numerical_transform_preprocessor


def build_scaler_preprocessor(model_type='ridge'):
    if model_type == 'ridge':
        standard_scaler = ColumnTransformer([
            ('standard_scaler', StandardScaler(), config.features_to_scale_ridge)
        ], remainder='passthrough', verbose_feature_names_out=False)

    elif model_type == 'lasso':
        standard_scaler = ColumnTransformer([
            ('standard_scaler', StandardScaler(), config.features_to_scale_lasso)
        ], remainder='passthrough', verbose_feature_names_out=False)

    return standard_scaler


def build_feature_drop_catboost_preprocessor():
    feature_drop_catboost_preprocessor = ColumnTransformer([
        ('drop_features', FeatureDropper(features_to_drop=config.features_to_drop_catboost), config.features_to_drop_catboost)
    ], remainder='passthrough', verbose_feature_names_out=False)

    return feature_drop_catboost_preprocessor


# ------------------------
# Other Transformers
# ------------------------
def build_target_regressor(model_type='LinearRegression'):
    model_map = {
        'LinearRegression': LinearRegression,
        'Ridge': Ridge,
        'RandomForest': RandomForestRegressor,
        'DecisionTree': DecisionTreeRegressor,
    }

    model_class = model_map.get(model_type)
    
    if model_class is None:
        raise ValueError(f'model_type {model_type} is not recognized')
    
    target_regressor = TransformedTargetRegressor(
        regressor=model_class(random_state=config.seed),
        transformer=PowerTransformer(method='box-cox', standardize=False)
    )

    return target_regressor


# ------------------------
# Pipelines
# ------------------------
def build_linear_preprocessing_pipeline():
    final_preprocessing_pipeline = Pipeline([
        ('data_cleaner', DataCleaner()),
        ('nulls', build_null_preprocessor()),
        ('feature_engineering', build_feature_engineer_preprocessor()),
        ('grlivarea_hinge', GrLivAreaHingeTransformer()),
        ('rare_cats_grouper', RareCategoryGrouper()), 
        ('custom_onehot_encoding', CustomOneHotEncoder(model_type='linear')),
        ('cat_encoding', build_categorical_encoding_preprocessor()),
        ('feature_interactions', CustomFeatureInteractions(model_type='ridge')),
        ('polynomial_features', build_polynomials_preprocessor()), 
        ('power_transform', build_powertransformer_preprocessor()),
        ('standard_scaler', build_scaler_preprocessor(model_type='ridge')),
        ('feature_dropper', FeatureDropper(features_to_drop=config.features_to_drop_ridge))
    ])
    
    return final_preprocessing_pipeline


def build_xgbtree_preprocessing_pipeline():
    preprocessing_pipeline_xgbtree = Pipeline([
        ('data_cleaner', DataCleaner()),
        ('nulls', build_null_preprocessor()),
        ('feature_engineering', build_feature_engineer_preprocessor_()),
        ('rare_cats_grouper', RareCategoryGrouper()), 
        ('custom_onehot_encoding', CustomOneHotEncoder(model_type='xgbtree')),
        ('cat_encoding', build_categorical_encoding_preprocessor(model_type='xgbtree')),
        ('feature_interactions', CustomFeatureInteractions(model_type='xgbtree')),
        ('feature_dropper', FeatureDropper(features_to_drop=config.features_to_drop_xgb)), 
    ])
    
    return preprocessing_pipeline_xgbtree


def build_lgbm_preprocessing_pipeline():
    preprocessing_pipeline_xgbtree = Pipeline([
        ('data_cleaner', DataCleaner()),
        ('nulls', build_null_preprocessor()),
        ('feature_engineering', build_feature_engineer_preprocessor_()),
        ('rare_cats_grouper', RareCategoryGrouper()), 
        ('custom_onehot_encoding', CustomOneHotEncoder(model_type='xgbtree')),
        ('cat_encoding', build_categorical_encoding_preprocessor(model_type='xgbtree')),
        ('feature_interactions', CustomFeatureInteractions(model_type='lgbm')),
        ('feature_dropper', FeatureDropper(features_to_drop=config.features_to_drop_xgb)), 
    ])
    
    return preprocessing_pipeline_xgbtree


def build_rf_preprocessing_pipeline():
    preprocessing_pipeline_rf = Pipeline([
        ('data_cleaner', DataCleaner()),
        ('nulls', build_null_preprocessor()),
        ('feature_engineering', build_feature_engineer_preprocessor_()),
        ('rare_cats_grouper', RareCategoryGrouper()), 
        ('custom_onehot_encoding', CustomOneHotEncoder(model_type='xgbtree')),
        ('cat_encoding', build_categorical_encoding_preprocessor(model_type='rf')),
        ('feature_dropper', FeatureDropper(features_to_drop=config.features_to_drop_xgb)), 
    ])
    
    return preprocessing_pipeline_rf

    
def build_catboost_preprocessing_pipeline():
    preprocessing_pipeline_catboost = Pipeline([
        ('data_cleaner', DataCleaner()),
        ('nulls', build_null_preprocessor()),
        ('feature_engineering', build_feature_engineer_preprocessor_()),
        ('custom_onehot_encoding', CustomOneHotEncoder(model_type='catboost')),
        ('feature_interactions', CustomFeatureInteractions(model_type='catboost')),
        ('feature_dropper', FeatureDropper(features_to_drop=config.features_to_drop_catboost))
    ])
    
    return preprocessing_pipeline_catboost


def build_linear_model_pipeline(model_type='LinearRegression', **kwargs):
    model_map = {
        'LinearRegression': LinearRegression,
        'Ridge': Ridge,
        'Lasso': Lasso,
        'ElasticNet': ElasticNet
    }

    model_class = model_map.get(model_type)
    
    if model_class is None:
        raise ValueError(f'model_type {model_type} is not recognized')
    
    if model_type=='Ridge':
        linear_model_pipeline = Pipeline([
        ('preprocessing', build_linear_preprocessing_pipeline()),
        ('regressor', Ridge(**kwargs))
        ])
    

    elif model_type=='Lasso':
        linear_model_pipeline = Pipeline([
        ('preprocessing', build_linear_preprocessing_pipeline()),
        ('regressor', Lasso(**kwargs))
        ])

    
    elif model_type=='ElasticNet':
        linear_model_pipeline = Pipeline([
            ('preprocessing', build_linear_preprocessing_pipeline()),
            ('regressor', ElasticNet(**kwargs))
        ])


    return linear_model_pipeline


def build_catboost_model_pipeline(**kwargs):
    catboost_model_pipeline = Pipeline([
        ('preprocessing', build_catboost_preprocessing_pipeline()),
        ('regressor', CatBoostRegressor(random_state=config.seed, **kwargs))
        ])

    return catboost_model_pipeline


def build_xgb_model_pipeline(**kwargs):
    xgb_model_pipeline = Pipeline([
        ('preprocessing', build_xgbtree_preprocessing_pipeline()),
        ('regressor', XGBRegressor(**kwargs))
    ])

    return xgb_model_pipeline


def build_lgbm_model_pipeline(**kwargs):
    lgbm_model_pipeline = Pipeline([
        ('preprocessing', build_lgbm_preprocessing_pipeline()),
        ('regressor', LGBMRegressor(**kwargs))
    ])

    return lgbm_model_pipeline


def build_rf_model_pipeline(**kwargs):
    rf_model_pipeline = Pipeline([
        ('preprocessing', build_rf_preprocessing_pipeline()),
        ('regressor', RandomForestRegressor(**kwargs))
    ])

    return rf_model_pipeline