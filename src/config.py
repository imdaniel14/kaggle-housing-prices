import pandas as pd
import numpy as np
import random

#from src.utils import rmsle_log_scorer

import sklearn
from sklearn.model_selection import KFold, RepeatedKFold, StratifiedKFold
from sklearn.metrics import mean_squared_error, make_scorer
from scipy.stats import uniform, randint, loguniform



# ------------------------
# Settings
# ------------------------
pd.set_option('display.max_columns', None)
sklearn.set_config(transform_output='pandas')


# ------------------------
# Paths
# ------------------------
raw_data_path = 'data/raw/train.csv'
test_data_path = 'data/raw/test.csv'
processed_data_dir = 'data/processed/'

processed_data_path = 'data/processed/processed_train_data.csv'
initial_processed_data_path = 'data/processed/processed_train_data_initial.csv'

model_path_ridge = 'models/best_model_ridge.pkl'
model_path_lasso = 'models/lasso_pipeline.pkl'
model_path_xgblinear = 'models/xgblinear_pipeline.pkl'
model_path_xgb = 'models/best_model_xgb.pkl'
model_path_catboost = 'models/best_model_catboost.pkl'
model_path_stack = 'models/stackingregressor_pipeline.pkl'



# ------------------------
# Constants
# ------------------------
# 47 is promising
seed = 47
np.random.seed(seed)

target = 'SalePrice'

# thresholds for RareCategoryBinner
rare_threshold = 0.06
very_rare_threshold = 0.04

bin_rare = 'rare'


# ------------------------
# Feature Groups For EDA
# ------------------------
features_num_eda = ['LotFrontage', 'LotArea', 'MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                    '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'GarageArea', 'WoodDeckSF', 'OpenPorchSF',
                    'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'MiscVal']

features_cat_eda = ['OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', 'BsmtFullBath', 'BsmtHalfBath',
                    'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 'GarageYrBlt', 
                    'GarageCars', 'MoSold', 'YrSold', 'MSSubClass', 'MSZoning', 'Street', 'Alley', 'LotShape', 'LandContour',
                    'Utilities', 'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType',
                    'HouseStyle', 'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'ExterQual',  
                    'ExterCond', 'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 
                    'Heating', 'HeatingQC', 'CentralAir', 'Electrical', 'KitchenQual', 'Functional', 'FireplaceQu', 
                    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond', 'PavedDrive', 'PoolQC', 'Fence',
                    'MiscFeature', 'SaleType', 'SaleCondition']

features_ordinal = ['OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', 'BsmtFullBath', 'BsmtHalfBath', 
                    'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 
                    'GarageYrBlt', 'GarageCars', 'MoSold', 'YrSold']

# some current nominal features are clearly ordinal but for EDA, will be defined later
features_nominal = ['MSSubClass', 'MSZoning', 'Street', 'Alley', 'LotShape', 'LandContour', 'Utilities', 
                    'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle', 
                    'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'ExterQual', 'ExterCond', 
                    'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 'Heating',
                    'HeatingQC', 'CentralAir', 'Electrical', 'KitchenQual', 'Functional', 'FireplaceQu', 'GarageType',
                    'GarageFinish', 'GarageQual', 'GarageCond', 'PavedDrive', 'PoolQC', 'Fence', 'MiscFeature',
                    'SaleType', 'SaleCondition']

# features related to time
features_time = ['YearBuilt', 'YearRemodAdd', 'GarageYrBlt', 'MoSold', 'YrSold']

# feature segments for deep-dive onto related features
features_basement = ['BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath', 
                     'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2']

features_garage = ['GarageArea', 'GarageCars', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond']

features_porch = ['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']

features_cat_rare = ['SaleType', 'SaleCondition', 'RoofStyle', 'RoofMatl', 'MSZoning', 'BsmtFinType2',
                     'LotConfig', 'LandSlope', 'LandContour', 'Heating', 'GarageType', 'Functional', 
                     'Foundation', 'Exterior1st', 'Exterior2nd', 'Electrical', 'Condition1', 'Condition2']


# ------------------------
# Imputation Strategy
# ------------------------
features_custom_imputer = {
    'features_impute_zero': ['BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath', 
                             'GarageCars', 'GarageArea',
                             'PoolArea', 'MiscVal', 'Fireplaces', 'MasVnrArea', 'WoodDeckSF',
                             'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch'],

    'features_impute_none': ['Alley', 'Fence'],

    'features_impute_custom': ['BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 
                               'GarageYrBlt', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond', 
                               'PoolQC', 'MiscFeature', 'FireplaceQu', 'MasVnrType'],

    'features_check_custom': ['TotalBsmtSF', 'TotalBsmtSF', 'TotalBsmtSF', 'TotalBsmtSF', 'TotalBsmtSF',
                              'GarageArea', 'GarageArea', 'GarageArea', 'GarageArea', 'GarageArea',
                              'PoolArea', 'MiscVal', 'Fireplaces', 'MasVnrArea'],

    'condition_logic': ['==', '==', '==', '==', '==',
                        '==', '==', '==', '==', '==',
                        '==', '==', '==', '<'],

    'condition_values': [0, 0, 0, 0, 0,
                         0, 0, 0, 0, 0,
                         0, 0, 0, 5],

    'impute_values': ['none', 'none', 'none', 'none', 'none',
                      0, 'none', 'none', 'none', 'none',
                      'none', 'none', 'none', 'none']
}

features_custom_nulls = ['BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath', 
                         'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
                         'GarageCars', 'GarageArea', 'GarageYrBlt', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                         'PoolArea', 'MiscVal', 'Fireplaces', 'MasVnrArea', 'WoodDeckSF',
                         'PoolQC', 'MiscFeature', 'FireplaceQu', 'MasVnrType', 'Alley', 'Fence',
                         'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']

features_num_remainder = ['1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'YearBuilt', 'YearRemodAdd',
                          'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd',
                          'MoSold', 'YrSold', 'OverallQual', 'OverallCond']

features_cat_remainder = ['MSSubClass', 'MSZoning', 'Street', 'LotShape', 'LandContour',
                          'Utilities', 'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType',
                          'HouseStyle', 'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'ExterQual',  
                          'ExterCond', 'Foundation', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical', 'KitchenQual', 
                          'Functional', 'PavedDrive', 'SaleType', 'SaleCondition']

features_lot_imputer = {    
    'lot_feature_x': 'LotArea',
    'lot_feature_y': 'LotFrontage'
}


# ------------------------
# Feature Engineering
# ------------------------
features_engineering_age = {
    'sold_year_cols': ['YrSold', 'YrSold', 'YrSold'],
    'built_year_cols': ['YearBuilt', 'GarageYrBlt', 'YearRemodAdd'],
    'new_feature_names': ['HomeAge', 'GarageAge', 'RemodAge']
}

features_engineering_porch = {
    'porch_features': ['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']
}

features_engineering_bathroom = {
    'bathroom_features': ['BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath']
}

features_engineering_rarebinner = {
    'features_rare': ['MSSubClass', 'RoofStyle'],
    'rare_threshold': rare_threshold,
    'very_rare_threshold': very_rare_threshold,
    'bin_rare': bin_rare,
    'target': target
}

features_engineering_rarebinner_ = {
    'features_rare': ['MSSubClass', 'Neighborhood', 'RoofStyle'],
    'rare_threshold': rare_threshold,
    'very_rare_threshold': very_rare_threshold,
    'bin_rare': bin_rare,
    'target': target
}

# feature interactions
features_interactions_ohe = ['Neighborhood', 'MSZoning', 'OverallCond', 'BsmtFinType1', 'HouseStyle', 
                             'MiscFeature', 'Condition1', 'Foundation', 'SaleCondition', 
                             'ExterQual', 'KitchenQual', 'OverallQual']

#features_interactions_ordinal = ['ExterQual', 'KitchenQual']

features_poly = ['GrLivArea', 'OverallQual', 'TotalBsmtSF', 'GarageArea']

features_interaction_ordinal_order = [
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['Po', 'Fa', 'TA', 'Gd', 'Ex']
]

features_interactions_scale = ['GrLivArea', 'TotalBsmtSF', 'HomeAgeAtSale', 'GarageCars', 'HomeAgeSinceRemodel',
                               'LotArea', 'num_bathrooms', 'Fireplaces', 'GarageArea', 
                               'TotalPorch', 'PoolArea', 'GarageAgeAtSale']

features_interactions_all = ['GrLivArea', 'OverallQual', 'TotalBsmtSF', 'HomeAgeAtSale', 'Neighborhood', 'MSZoning',
                              'GarageCars', 'HomeAgeSinceRemodel', 'LotArea', 'num_bathrooms', 'Fireplaces', 'GarageArea', 
                              'ExterQual', 'KitchenQual', 'TotalPorch', 'PoolArea', 'OverallCond', 'BsmtFinType1', 'HouseStyle', 
                              'MiscFeature', 'Condition1', 'Foundation', 'SaleCondition']

features_to_drop_ = ['Id', 'MSSubClass', 'LotFrontage', 'Street', 'Alley',
                     'LotShape', 'LandContour', 'Utilities', 'LotConfig', 'LandSlope', 
                     'Condition2', 'BldgType', 'RoofStyle', 
                     'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'MasVnrArea', 
                     'ExterCond', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinSF1', 
                     'BsmtFinType2', 'BsmtFinSF2', 'BsmtUnfSF', 'Heating', 'HeatingQC', 'CentralAir',
                     'Electrical', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'BsmtFullBath', 
                     'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 
                     'TotRmsAbvGrd', 'Functional', 'FireplaceQu','GarageType',  
                     'GarageFinish', 'GarageQual', 'GarageCond', 'PavedDrive', 
                     'WoodDeckSF', 'PoolQC', 'Fence', 'MiscVal', 'MoSold', 'SaleType']

neighborhood_static_zone = ['Blueste', 'BrDale', 'ClearCr', 'Gilbert', 'MeadowV', 'NPkVill',
                            'NWAmes', 'NoRidge', 'StoneBr', 'Timber', 'Veenker']


# ------------------------
# Categorical Encoding
# ------------------------
### ONEHOTENCODING
features_oh_enc_all = ['neighborhood_tier']

### TARGETENCODING
features_target_enc = ['Neighborhood', 'MSSubClass', 'HouseStyle', 'Exterior1st', 'Exterior2nd']


### ORDINALENCODING
ordinal_categories_cat = ['ExterQual', 'HeatingQC', 'KitchenQual',
                          'BsmtQual', 'FireplaceQu', 'GarageQual',
                          'PoolQC', 'BsmtExposure', 'GarageCond',
                          'BsmtCond', 'ExterCond']

ordinal_categories_cat_catboost = ['ExterQual', 'HeatingQC', 'KitchenQual',
                                   'BsmtQual', 'FireplaceQu', 'GarageQual',
                                   'PoolQC', 'BsmtExposure', 'GarageCond',
                                   'BsmtCond', 'ExterCond']


features_ordinal_order = [
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'No', 'Mn', 'Av', 'Gd'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['Po', 'Fa', 'TA', 'Gd', 'Ex']
]

features_ordinal_order_catboost = [
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'No', 'Mn', 'Av', 'Gd'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['none', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    ['Po', 'Fa', 'TA', 'Gd', 'Ex']
]

features_multihotencode = [['Exterior1st', 'Exterior2nd']]
features_multihotencode_prefixes = ['Exterior']
multihotencode_cats_to_drop = ['none']
features_multihotencode_ = ['Exterior1st', 'Exterior2nd']

# ------------------------
# Processed Feature Groupings
# ------------------------
features_to_drop_ridge = ['1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd',
                          'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'BsmtFinType1', 'BsmtFinType2',
                          'GarageCars', 'GarageType', 'GarageFinish', 'GarageAge', 
                          'MoSold', 'YrSold', 'YearBuilt', 'GarageYrBlt', 'YearRemodAdd', 
                          'Id', 'MiscVal', 'Utilities', 'Street', 'Alley', 'Fence', 'Heating', 'Electrical',
                          'MiscFeature', 'PoolArea', 'PoolQC', 'PavedDrive', 'CentralAir', 
                          'LotShape', 'LandContour', 'LotConfig', 'LandSlope', 
                          'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 
                          'RoofMatl', 'BldgType', 'RoofStyle', 'MasVnrType', 'Foundation',
                          'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch',
                          'Condition1', 'Condition2', 'Functional', 'SaleCondition', 'MSZoning', 'SaleType'
                          ]


features_to_drop_lasso = ['1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd',
                          'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'BsmtFinType1', 'BsmtFinType2',
                          'GarageCars', 'GarageType', 'GarageFinish', 'GarageAge', 
                          'MoSold', 'YrSold', 'YearBuilt', 'GarageYrBlt', 'YearRemodAdd', 
                          'Id', 'MiscVal', 'Utilities', 'Street', 'Alley', 'Fence', 'Heating', 'Electrical',
                          'MiscFeature', 'PoolArea', 'PoolQC', 'PavedDrive', 'CentralAir', 
                          'LotShape', 'LandContour', 'LotConfig', 'LandSlope', 
                          'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 
                          'RoofMatl', 'BldgType', 'RoofStyle', 'MasVnrType', 'Foundation',
                          'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch',
                          'Condition1', 'Condition2', 'Functional', 'SaleCondition', 'MSZoning', 'SaleType'
                          ]


features_to_drop_xgb = ['GarageAge', 'Id', 'MiscVal', 'Utilities', 'Street', 'Fence',
                        'MiscFeature', 'PoolArea', 'PoolQC',
                        'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 
                        'RoofMatl', 'LandContour', 'RoofStyle', 'Electrical', 
                        'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch',
                        'Condition2', 

                        # custom onehot-encoded feature
                        'MSZoning', 'Alley', 'LotShape', 'LotConfig', 'LandSlope',
                        'Condition1', 'BldgType', 'MasVnrType', 'Foundation', 
                        'BsmtFinType1', 'BsmtFinType2', 'Heating', 'CentralAir', 'Functional',
                        'GarageType', 'GarageFinish', 'PavedDrive', 'SaleType', 'SaleCondition'
                        ]


features_to_drop_rf = [
    'Id', 'MiscVal', 'Utilities', 'Street', 'Fence',
    'MiscFeature', 'PoolArea', 'PoolQC',
    'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 
    'RoofMatl', 
    'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch',
    'Condition2'
]



features_to_drop_catboost = ['GarageAge', 'Id', 'MiscVal', 'Utilities', 'Street', 'Fence',
                             'MiscFeature', 'PoolArea', 'PoolQC',
                             'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 
                             'RoofMatl', 
                             'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch',
                             'Condition2'
                             ]


instances_to_drop_initial = [1299, 524, 633, 969, 1325, 463, 411]
instances_to_drop = [1299, 524, 1325, 250, 314, 336, 633]
idxs_to_drop_all = [523, 1298]
idxs_to_drop_train = [249, 313, 335, 706] 


features_to_transform = ['MasVnrArea', 'LotArea', 'LotFrontage', 'GarageArea', 'BsmtUnfSF', 'BsmtFinSF1', 
                          'LowQualFinSF', 'WoodDeckSF', 'total_porch',
                          'GrLivArea', 'GrLivArea_abv_1400', 'GrLivArea_abv_2500']

features_to_scale_ridge = ['LotFrontage', 'LotArea', 'MasVnrArea', 
                           'TotalBsmtSF', 'BsmtCond', 'BsmtQual', 'BsmtExposure', 'BsmtUnf_proportion', 
                           'GarageArea', 'GarageCond', 'GarageQual',  
                           'HomeAge', 'RemodAge',
                           'BedroomAbvGr', 'KitchenAbvGr', 'Fireplaces', 'num_bathrooms', 'TotRmsAbvGrd',
                           'GrLivArea', 'OverallQual', 'ExterQual', 'ExterCond', 'OverallCond',  
                           'HeatingQC', 'FireplaceQu', 'KitchenQual', 
                           'GrLivArea_abv_1400', 'GrLivArea_abv_2500', 'LowQualFin_proportion', 
                           'total_porch', 'WoodDeckSF', 
                           'Neighborhood', 'MSSubClass', 'HouseStyle', 'Exterior1st', 'Exterior2nd',
                           'overallqualXkitchenqual',
                           'GrLivArea^2', 'GrLivArea OverallQual', 'GrLivArea TotalBsmtSF', 'GrLivArea GarageArea',
                           'OverallQual^2', 'OverallQual TotalBsmtSF', 'OverallQual GarageArea', 'TotalBsmtSF^2',
                           'TotalBsmtSF GarageArea', 'GarageArea^2']

features_to_scale_lasso = ['LotFrontage', 'LotArea', 'MasVnrArea', 
                           'TotalBsmtSF', 'BsmtCond', 'BsmtQual', 'BsmtExposure', 'BsmtUnf_proportion', 
                           'GarageArea', 'GarageCond', 'GarageQual',  
                           'HomeAge', 'RemodAge',
                           'BedroomAbvGr', 'KitchenAbvGr', 'Fireplaces', 'num_bathrooms', 'TotRmsAbvGrd',
                           'GrLivArea', 'OverallQual', 'ExterQual', 'ExterCond', 'OverallCond',  
                           'HeatingQC', 'FireplaceQu', 'KitchenQual', 
                           'GrLivArea_abv_1400', 'GrLivArea_abv_2500', 'LowQualFin_proportion', 
                           'total_porch', 'WoodDeckSF', 
                           'Neighborhood', 'MSSubClass', 'HouseStyle', 'Exterior1st', 'Exterior2nd',
                           'overallqualXkitchenqual']


features_to_cast = ['Neighborhood', 'BldgType', 'HouseStyle', 'MasVnrType', 'BsmtFinType1',
                    'Functional', 'SaleType', 'SaleCondition', 'MSSubClass', 'LotConfig', 
                    'LandContour', 'LotShape', 'MSZoning', 'Foundation', 'PavedDrive', 
                    'Exterior1st', 'Exterior2nd', 'Condition1', 'GarageType', 'GarageFinish',
                    'Electrical', 'Heating', 'neighborhood_tier']

cat_features_catboost = ['MSSubClass', 'MSZoning', 'Alley', 'LotShape', 'LandContour',
                         'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 'BldgType', 
                         'HouseStyle', 'RoofStyle', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 
                         'ExterQual', 'ExterCond', 'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 
                         'Heating', 'HeatingQC', 'CentralAir', 'Electrical', 'KitchenQual', 'Functional', 
                         'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond', 'PavedDrive',
                         'SaleType', 'SaleCondition', 'BsmtFinType1', 'BsmtFinType2']


important_features = [
    'GrLivArea', 'LotArea', '1stFlrSF', 'overallqualXgrlivarea_log',
    'overallqualXtotalbsmtarea', 'overallqualXoverallcond', 'num_bathrooms',
    'Neighborhood', 'OverallCond', 'BsmtFinSF1', 'TotalBsmtFinSF',
    'SaleCondition_Abnorml', 'overallqualXneighborhood', 'total_porch',
    'overallqualXgaragearea', 'BsmtExposure', 'garagescore', 'YearRemodAdd',
    'MSSubClass', 'TotalBsmtSF', 'HomeAge', 'overallqualXremodage',
    'RemodAge', '2ndFlrSF', 'overallqualXyearbuilt', 'CentralAir_N',
    'HeatingQC', 'TotRmsAbvGrd', 'FireplaceQu', 'WoodDeckSF', 'Fireplaces',
    'YearBuilt', 'overallqualXhomeage', 'SaleType_New', 'LotConfig_CulDSac',
    'KitchenQual', 'BedroomAbvGr', 'BsmtQual', 'BsmtUnf_proportion',
    'GarageYrBlt', 'Condition1_Negative', 'LotFrontage', 'MSZoning_RL',
    'PavedDrive_Y', 'GarageCars', 'Living_to_Lot_Ratio', 'SaleCondition_Partial',
    'GarageArea', 'has_fireplace', 'GarageCond', 'ExterQual', 'Exterior1st',
    'HouseStyle', 'has_porch', 'OverallQual', 'BsmtUnfSF', 'Foundation_PConc',
    'GarageQual'
]

# ------------------------
# Modeling
# ------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=seed)
cv_ = KFold(n_splits=5, shuffle=True, random_state=(seed+1))
scv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

# custom scorer as Kaggle metric is RMSE on log-transformed values
def rmsle_scorer(y_true, y_pred):
    '''
    '''

    return np.sqrt(mean_squared_error(y_true, y_pred))


def make_stratified_cv(y, n_splits=5, seed=seed, n_bins=10):
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates='drop')
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    splits = list(skf.split(np.zeros_like(y), bins))
    return splits


#kaggle_rmsle_scorer = make_scorer(rmsle_scorer, greater_is_better=False)

grid_kwargs = {
    #'cv': cv,
    #'scoring': kaggle_rmsle_scorer,
    'error_score': 'raise',
    'n_jobs': -1
}

param_grid_ridge = {
    'regressor__alpha': np.linspace(0.001, 10, 50)
}

param_grid_lasso = {
    'regressor__alpha': np.linspace(1e-8, 1e-3 , 50)
}

param_grid_elasticnet = {
    'regressor__alpha': [0.0001, 0.0005, 0.001, 0.005, 0.01],
    'regressor__l1_ratio': [0.3, 0.5, 0.7]
}

param_grid_rf = {
    'regressor__n_estimators': [400, 500, 600, 700, 800],
    'regressor__max_depth': [10, 12, 14, 16, 18, 20, 22, 24],
    'regressor__min_samples_split': [3, 6, 9, 12, 15],
    'regressor__min_samples_leaf': [1, 3, 6, 9, 12],
    'regressor__max_features': ['sqrt', 'log2', 0.3, 0.5, 0.7],
    'regressor__bootstrap': [True],
    'regressor__max_samples': [0.6, 0.7, 0.8, 0.9]
}

param_distributions_xgbtree = {
    "regressor__max_depth": [3, 4],
    "regressor__learning_rate": [0.01, 0.05],
    "regressor__n_estimators": [1300, 1800],
    "regressor__subsample": [0.6, 0.7, 0.8],
    "regressor__colsample_bytree": [0.6, 0.7, 0.8],
    "regressor__min_child_weight": [5, 10, 15],
    "regressor__reg_lambda": [5, 10, 15],
    "regressor__reg_alpha": [0.05, 0.1],
    "regressor__gamma": [0.1, 0.2, 0.3]
}


param_distributions_catboost = {
    "regressor__iterations": [1000, 1250],
    "regressor__depth": randint(4, 9),
    "regressor__learning_rate": uniform(0.02, 0.08),

    "regressor__subsample": uniform(0.6, 0.35),
    "regressor__min_data_in_leaf": randint(1, 30),

    "regressor__colsample_bylevel": uniform(0.5, 0.45),

    "regressor__l2_leaf_reg": uniform(1, 9),
    "regressor__random_strength": uniform(0, 5),
    "regressor__bagging_temperature": uniform(0, 1)
}

catboost_best_params = {
    'depth': 5,
    'learning_rate': 0.03,
    'subsample': 0.6,
    'colsample_bylevel': 0.78,
    'min_data_in_leaf': 15,
    'random_strength': 2,
    'l2_leaf_reg': 10,
    'bagging_temperature': 0.5
}


params_best_ridge = {
    'alpha': 15
}

params_best_lasso = {
    'alpha': 0.00020408171224489796
}

params_best_xgblinear = {
    'feature_selector': 'cyclic',
    'learning_rate': 0.35,
    'n_estimators': 7000,
    'reg_lambda': 0.01,
    'reg_alpha': 0
}

params_best_xgbtree = {
    'colsample_bytree': 0.4,
    'gamma': 0.0,
    'learning_rate': 0.03,
    'max_depth': 2,
    'min_child_weight': 12,
    'n_estimators': 1500,
    'subsample': 0.7,
    'lambda': 12,
    'alpha': 0.5
}

params_best_catboost = {
    'subsample': 0.75, 
    'random_strength': 3.0,
    'learning_rate': 0.03,
    'leaf_estimation_iterations': 2,
    'l2_leaf_reg': 35,
    'iterations': 1800,
    'max_depth': 2,
    'colsample_bylevel':0.6
}

param_grid_votingregressor = {
    'weights': [
        (0.3, 0.3, 0.4),
        (0.3, 0.4, 0.3),
        (0.2, 0.4, 0.4),
        (0.2, 0.5, 0.3)
]}

param_grid_votingregressor_ = {
    'weights': [
        (0.5, 0.3, 0.05, 0.05, 0.05, 0.05),
        (0.3, 0.5, 0.05, 0.05, 0.05, 0.05),
        (0.3, 0.3, 0.05, 0.1, 0.1, 0.05),
        (0.25, 0.25, 0.05, 0.125, 0.2, 0.125)
]}

param_grid_stackingregressor = {
    'final_estimator__alpha': [15, 30, 50]
}


