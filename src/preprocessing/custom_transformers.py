import pandas as pd
from pandas.api.types import is_object_dtype
import numpy as np

from src import config

from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PowerTransformer, MultiLabelBinarizer, TargetEncoder
from sklearn.model_selection import train_test_split

from collections import defaultdict

from scipy.stats import skew


class DataCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()
        X_transformed.loc[X_transformed['MasVnrType'].isnull(), 'MasVnrArea'] = 0
        X_transformed.loc[(X_transformed['BsmtExposure'].isnull()) & (X_transformed['TotalBsmtSF']>0), 'BsmtExposure'] = 'No'
        X_transformed.loc[(X_transformed['BsmtFinType2'].isnull()) & (X_transformed['TotalBsmtSF']>0), 'BsmtFinType2'] = 'Unf'
        X_transformed.loc[X_transformed['Exterior2nd'] == 'Brk Cmn', 'Exterior2nd'] = 'BrkComm'
        X_transformed.loc[X_transformed['Exterior2nd'] == 'Wd Shng', 'Exterior2nd'] = 'WdShing'
        X_transformed.loc[X_transformed['Exterior2nd'] == 'CmentBd', 'Exterior2nd'] = 'CemntBd'

        return X_transformed


class CustomImputer(BaseEstimator, TransformerMixin):
    def __init__(self, features_impute_zero, features_impute_none, features_impute_custom, features_check_custom, condition_logic, condition_values, impute_values):
        '''
        Initializes the transformer to identify and impute null instances for certain features where certain conditions in other features are met
        Note that features_impute_custom, features_check_custom, condition_logic, condition_values, and impute_values must be of same length
        
        Parameters:
        -----------
        features_impute_zero: list of str
            list of features to impute with values of 0 (see 02_preprocessing.ipynb for details)
        features_impute_none: list of str
            list of features to impute with values of "none" (see 02_preprocessing for details)
        features_impute_custom: list of str
            list of features to impute nulls
        features_check_custom: list of str
            list of features to check for values of 0
        condition_logic: list of str
            list of either ">", "<", or "==" to determine the logic at which to evaluate against the condition_value
        condition_values: list of int
            list of int specifying the threshold at which to check the condition
        impute_values: list of int and/or str
            list of values to impute null with
        '''

        self.features_impute_zero = features_impute_zero
        self.features_impute_none = features_impute_none
        self.features_impute_custom = features_impute_custom
        self.features_check_custom = features_check_custom
        self.condition_logic = condition_logic
        self.condition_values = condition_values
        self.impute_values = impute_values

    def fit(self, X, y=None):
        # validate input lengths
        if not all(len(lst) == len(self.features_impute_custom) for lst in [
            self.features_check_custom, self.condition_logic, self.condition_values, self.impute_values]):
            raise ValueError('features_impute_custom, features_check_custom, condition_logic, condition_values and impute_values must have same length')
        
        self.modes_ = []
        for feature in self.features_impute_custom:
            # to deal with certain features with too many nulls causing all null values during CV, custom impute hardcoded 'none'
            mode_series = X[feature].mode(dropna=True)
            if mode_series.empty and pd.api.types.is_object_dtype(X[feature]):
                self.modes_.append('none')
            elif mode_series.empty and not pd.api.types.is_object_dtype(X[feature]):
                    self.modes_.append(0)
            else:
                self.modes_.append(mode_series.iloc[0])
        
        return self
    

    def transform(self, X, y=None):
        X_transformed = X.copy()

        for feature in self.features_impute_zero:
            X_transformed.loc[X_transformed[feature].isnull(), feature] = 0

        for feature in self.features_impute_none:
            X_transformed.loc[X_transformed[feature].isnull(), feature] = 'none'

        for i in range(len(self.features_impute_custom)):
            is_null = X_transformed[self.features_impute_custom[i]].isnull()
            check_feature = X_transformed[self.features_check_custom[i]]
            threshold = self.condition_values[i]
            logic = self.condition_logic[i]
            mode = self.modes_[i]

            if logic == "==":
                mask = is_null & (check_feature == threshold)
            elif logic == "<":
                mask = is_null & (check_feature < threshold)
            elif logic == ">":
                mask = is_null & (check_feature > threshold)
            else:
                raise ValueError(f"Invalid logic operator: {logic}")

            other_nulls = is_null & ~mask

            X_transformed.loc[mask, self.features_impute_custom[i]] = self.impute_values[i]
            X_transformed.loc[other_nulls, self.features_impute_custom[i]] = mode
        
        return X_transformed
    


class CustomLotFrontageImputer(BaseEstimator, TransformerMixin):
    def __init__(self, lot_feature_x='LotArea', lot_feature_y='LotFrontage'):
        '''
        Initializes the transformer to impute null instances for LotFrontage using linear regression predictions with LotArea as the independent variable
        Note that LotArea nulls must be imputed first.

        Parameters:
        -----------
        lot_feature_x: str
            feature name for the independent variable - 'LotArea'
        lot_feature_y: str
            feature name for the target variable - 'LotFrontage'
        '''

        self.lot_feature_x = lot_feature_x
        self.lot_feature_y = lot_feature_y

    def fit(self, X, y=None):
        if X[self.lot_feature_x].isnull().sum() != 0:
            raise ValueError('LotArea nulls must be addressed before running CustomLotFrontageImputer')
        
        self.is_null = X[self.lot_feature_y].isnull()
        X_train = X.loc[~self.is_null, [self.lot_feature_x]]
        y_train = X.loc[~self.is_null, self.lot_feature_y]

        # fitception
        self.linreg_model = LinearRegression().fit(X_train, y_train)

        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()
        is_null_out = X[self.lot_feature_y].isnull()
        if is_null_out.sum() > 0:
            X_transformed.loc[is_null_out, self.lot_feature_y] = self.linreg_model.predict(X_transformed.loc[is_null_out, [self.lot_feature_x]])

        return X_transformed
    


class CustomAgeTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, sold_year_cols, built_year_cols, new_feature_names):
        '''
        Initializes the transformer to calculate custom age-related features
        
        Parameters:
        -----------
        sold_year_cols: list of str
            List of col names representing the "sold" year
            Must be the same lengths as built_year_cols and new_feature_names
        built_year_cols: list of str
            List of col names representing the "built" year
            Must be the same lengths as sold_year_cols and new_feature_names
        new_feature_names: list of str
            List of desired names for new "age" features
            Must be the same lengths as sold_year_cols and built_year_cols
        '''

        if not len(sold_year_cols) == len(built_year_cols) == len(new_feature_names):
            raise ValueError('All input parameter lists must have the same length')
        
        self.sold_year_cols = sold_year_cols
        self.built_year_cols = built_year_cols
        self.new_feature_names = new_feature_names

    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()
        
        for i in range(len(self.new_feature_names)):
            sold_year_col  = self.sold_year_cols[i]
            built_year_col = self.built_year_cols[i]
            new_feature = self.new_feature_names[i]
            
            X_transformed[new_feature] = X_transformed[sold_year_col] - X_transformed[built_year_col]
            X_transformed.loc[X_transformed[new_feature] == X_transformed[sold_year_col], new_feature] = 0

        return X_transformed


class CustomWoodDeckTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self
        
    def transform(self, X, y=None):
        X_transformed = X.copy()
        X_transformed['has_wooddeck'] = (X_transformed['WoodDeckSF']>0).astype(int)

        return X_transformed


class CustomPorchTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, porch_features):
        '''
        Initializes the transformer to create total_porch feature and a binary has_porch indicator and drop old porch-related features

        Parameters:
        -----------
        porch_features: list of str
            list of cols of porch features to be summed and to use in the has_porch binary feature
        '''

        self.porch_features = porch_features

    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()
        X_transformed['total_porch'] = X_transformed['OpenPorchSF'] + X_transformed['EnclosedPorch'] + X_transformed['3SsnPorch'] + X_transformed['ScreenPorch']
        X_transformed['has_porch'] = (X_transformed['total_porch'] > 0).astype(int)

        return X_transformed
    

class CustomSpaceTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, model_type='linear'):
        self.model_type = model_type
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()
        X_transformed['BsmtUnf_proportion'] = np.where(
            X_transformed['TotalBsmtSF'] > 0,
            X_transformed['BsmtUnfSF'] / X_transformed['TotalBsmtSF'],
            0
        )
        X_transformed['LowQualFin_proportion'] = np.where(
            X_transformed['GrLivArea'] > 0,
            X_transformed['LowQualFinSF'] / X_transformed['GrLivArea'],
            0
        )

        if self.model_type == 'tree':
            X_transformed['TotalBsmtFinSF'] = X_transformed['BsmtFinSF1'] + X_transformed['BsmtFinSF2']

        return X_transformed
    


class GrLivAreaHingeTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, column="GrLivArea", knots=[1400, 2500]):
        self.column = column
        self.knots = knots

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()

        # hinge(s): positive part after each knot
        for k in self.knots:
            hinge_name = self.column + "_abv_" + str(int(k))
            X_transformed[hinge_name] = np.maximum(0.0, X_transformed[self.column] - k)

        return X_transformed



class CustomOverallCondTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()

        is_poor = X_transformed['OverallCond'] <= 4
        is_average = (X_transformed['OverallCond'] == 5) 
        is_good = X_transformed['OverallCond'] > 5

        conditions = [is_poor, is_average, is_good]
        choices = ['poor', 'average', 'good']

        X_transformed['OverallCond'] = np.select(
            conditions,
            choices,
            default='unknown'
        )

        return X_transformed
    

class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.rare_neighborhoods_ = None
        self.rare_mssubclass = None
        

    def fit(self, X, y=None):
        neighborhood_counts = X['Neighborhood'].value_counts()
        self.rare_neighborhoods_ = neighborhood_counts[neighborhood_counts < 5].index.tolist()

        mssubclass_counts = X['MSSubClass'].value_counts()
        self.rare_mssubclass_ = mssubclass_counts[mssubclass_counts < 5].index.tolist()

        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()
        X_transformed['MSSubClass'] = X_transformed['MSSubClass'].astype(str)

        X_transformed.loc[X_transformed['Neighborhood'].isin(self.rare_neighborhoods_), 'Neighborhood'] = 'rare'
        X_transformed.loc[X_transformed['MSSubClass'].isin(self.rare_mssubclass_), 'MSSubClass'] = 'rare'

        return X_transformed


class CustomMSZoningTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, model_type='linear'):
        self.model_type = model_type
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()

        if self.model_type == 'linear': 
            X_transformed.loc[(X_transformed['MSZoning'] == 'FV') |
                              (X_transformed['MSZoning'] == 'C (all)') | 
                              (X_transformed['MSZoning'] == 'RH'), 'MSZoning'] = 'other'

        elif self.model_type == 'catboost':
            X_transformed['IDOTRRxC(ALL)'] = (
                (X_transformed['MSZoning'] == 'C (all)') & 
                (X_transformed['Neighborhood'] == 'IDOTRR')
            ).astype(int)

        return X_transformed


class CustomBathroomTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        '''
        Initializes the transformer to sum up all bathrooms into num_bathrooms feature
        '''
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()
        X_transformed['num_bathrooms'] = (X_transformed['BsmtFullBath']) + (X_transformed['BsmtHalfBath'] * 0.5) + (X_transformed['FullBath']) + (X_transformed['HalfBath'] * 0.5)

        return X_transformed 
    

class SimpleFrequencyBinner(BaseEstimator, TransformerMixin):
    def __init__(self, features_to_check, threshold=25):
        self.features_to_check = list(features_to_check)
        self.threshold = threshold

    def fit(self, X, y=None):
        self.rare_cats_bin_ = defaultdict(list)
        self.seen_cats_ = {}

        for feature in self.features_to_check:
            X[feature] = X[feature].astype(str)
            vc = X[feature].value_counts()
            self.seen_cats_[feature] = set(vc.index.tolist())
            for cat, freq in vc.items():
                if freq < self.threshold:
                    self.rare_cats_bin_[feature].append(cat)
        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()
        for feature in self.features_to_check:
            rare_list = self.rare_cats_bin_.get(feature, [])
            if rare_list:
                X_transformed[feature] = X_transformed[feature].astype(str)
                X_transformed.loc[X_transformed[feature].isin(rare_list), feature] = 'other'
                # unseen in fit
                X_transformed.loc[~X_transformed[feature].isin(self.seen_cats_[feature]), feature] = 'other'
        return X_transformed
    


class CustomOneHotEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, model_type='linaer'):
        self.model_type = model_type
        pass

    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()
        ######################################################################
        if self.model_type == 'linear':

            # MSZoning
            X_transformed['MSZoning_RL'] = (
                X_transformed['MSZoning'] == 'RL'
            ).astype(int)

            X_transformed['MSZoning_RM'] = (
                X_transformed['MSZoning'] == 'RM'
            ).astype(int)

            X_transformed['MSZoning_RH'] = (
                X_transformed['MSZoning'] == 'RH'
            ).astype(int)

            X_transformed['MSZoning_FV'] = (
                X_transformed['MSZoning'] == 'FV'
            ).astype(int)

            # Alley
            X_transformed['has_alley'] = (
                X_transformed['Alley'] != 'none'
            ).astype(int)

            # LotShape
            X_transformed['LotShape_IR1'] = (
                X_transformed['LotShape'] == 'IR1'
            ).astype(int)

            X_transformed['LotShape_IR2+IR3'] = (
                (X_transformed['LotShape'] == 'IR2') | 
                (X_transformed['LotShape'] == 'IR3')
            ).astype(int)

            # LandContour
            X_transformed['LandContour_HLS'] = (
                X_transformed['LandContour'] == 'HLS'
            ).astype(int)
            
            X_transformed['LandContour_Bnk'] = (
                X_transformed['LandContour'] == 'Bnk'
            ).astype(int)

            X_transformed['LandContour_Low'] = (
                X_transformed['LandContour'] == 'Low'
            ).astype(int)

            # LotConfig
            X_transformed['LotConfig_CulDSac'] = (
                X_transformed['LotConfig'] == 'CulDSac'
            ).astype(int)

            X_transformed['LotConfig_Corner'] = (
                X_transformed['LotConfig'] == 'Corner'
            ).astype(int)

            X_transformed['LotConfig_FR2+FR3'] = (
                (X_transformed['LotConfig'] == 'FR2') | 
                (X_transformed['LotConfig'] == 'FR3')
            ).astype(int)

            # LandSlope
            X_transformed['LandSlope_Mod+Sev'] = (
                (X_transformed['LandSlope'] == 'Mod') | 
                (X_transformed['LandSlope'] == 'Sev')
            ).astype(int)

            # Condition1+2
            X_transformed['Condition1_Positive'] = (
                (X_transformed['Condition1'] == 'PosA') | 
                (X_transformed['Condition1'] == 'PosN')
            ).astype(int)

            X_transformed['Condition1_Negative'] = (
                (X_transformed['Condition1'] == 'Artery') | 
                (X_transformed['Condition1'] == 'Feedr')
            ).astype(int)

            X_transformed['Condition1_Railroad'] = (
                (X_transformed['Condition1'] == 'RRNn') | 
                (X_transformed['Condition1'] == 'RRAn') |
                (X_transformed['Condition1'] == 'RRNe') |
                (X_transformed['Condition1'] == 'RRAe')
            ).astype(int)

            #X_transformed['Condition2_Positive'] = (
            #    (X_transformed['Condition2'] == 'PosA') | 
            #    (X_transformed['Condition2'] == 'PosN')
            #).astype(int)

            #X_transformed['Condition2_Negative'] = (
            #    (X_transformed['Condition2'] == 'Artery') | 
            #    (X_transformed['Condition2'] == 'Feedr')
            #).astype(int)

            #X_transformed['Condition2_Railroad'] = (
            #    (X_transformed['Condition2'] == 'RRNn') | 
            #    (X_transformed['Condition2'] == 'RRAn') |
            #    (X_transformed['Condition2'] == 'RRNe') |
            #    (X_transformed['Condition2'] == 'RRAe')
            #).astype(int)

            # BldgType
            X_transformed['BldgType_TwnhsE'] = (
                X_transformed['BldgType'] == 'TwnhsE'
            ).astype(int)

            X_transformed['BldgType_Twnhs'] = (
                X_transformed['BldgType'] == 'Twnhs'
            ).astype(int)

            X_transformed['BldgType_Duplex'] = (
                X_transformed['BldgType'] == 'Duplex'
            ).astype(int)

            X_transformed['BldgType_2fmCon'] = (
                X_transformed['BldgType'] == '2fmCon'
            ).astype(int)

            # RoofStyle
            X_transformed['RoofStyle_Hip'] = (
                X_transformed['RoofStyle'] == 'Hip'
            ).astype(int)

            X_transformed['RoofStyle_other'] = (
                (X_transformed['RoofStyle'] == 'Flat') | 
                (X_transformed['RoofStyle'] == 'Gambrel') | 
                (X_transformed['RoofStyle'] == 'Mansard') | 
                (X_transformed['RoofStyle'] == 'Shed')
            ).astype(int)

            # Exterior1st + Exterior2nd
            X_transformed.loc[X_transformed['Exterior1st'].isin(
                ['BrkComm', 'Stone', 'AsphShn', 'ImStucc', 'CBlock']
            ), 'Exterior1st'] = 'Rare'

            X_transformed.loc[X_transformed['Exterior2nd'].isin(
                ['ImStucc', 'Brk Cmn', 'Stone', 'AsphShn', 'Other', 'CBlock']
            ), 'Exterior2nd'] = 'Rare'

            # MasVnrType
            X_transformed['MasVnrType_Stone'] = (
                X_transformed['MasVnrType'] == 'Stone'
            ).astype(int)

            X_transformed['MasVnrType_BrkFace'] = (
                X_transformed['MasVnrType'] == 'BrkFace'
            ).astype(int)

            X_transformed['MasVnrType_BrkCmn'] = (
                X_transformed['MasVnrType'] == 'BrkCmn'
            ).astype(int)

            # Foundation
            X_transformed['Foundation_PConc'] = (
                X_transformed['Foundation'] == 'PConc'
            ).astype(int)

            X_transformed['Foundation_CBlock'] = (
                X_transformed['Foundation'] == 'CBlock'
            ).astype(int)

            X_transformed['Foundation_BrkTil'] = (
                X_transformed['Foundation'] == 'BrkTil'
            ).astype(int)

            X_transformed['Foundation_Slab'] = (
                X_transformed['Foundation'] == 'Slab'
            ).astype(int)

            # BasementGeneral
            X_transformed['has_basement'] = (
                X_transformed['TotalBsmtSF'] > 0
            ).astype(int)

            # BsmtFinType1
            X_transformed['BsmtFinType1_GLQ'] = (
                X_transformed['BsmtFinType1'] == 'GLQ'
            ).astype(int)

            X_transformed['BsmtFinType1_Unf'] = (
                X_transformed['BsmtFinType1'] == 'Unf'
            ).astype(int)

            X_transformed['BsmtFinType1_ALQ'] = (
                X_transformed['BsmtFinType1'] == 'ALQ'
            ).astype(int)

            X_transformed['BsmtFinType1_BLQ'] = (
                X_transformed['BsmtFinType1'] == 'BLQ'
            ).astype(int)

            X_transformed['BsmtFinType1_Rec'] = (
                X_transformed['BsmtFinType1'] == 'Rec'
            ).astype(int)

            # Heating
            X_transformed['Heating_Rare'] = (
                (X_transformed['Heating'] == 'Floor') |
                (X_transformed['Heating'] == 'Grav') |
                (X_transformed['Heating'] == 'Wall') |
                (X_transformed['Heating'] == 'OthW')
            ).astype(int)

            # CentralAir
            X_transformed['CentralAir_N'] = (
                X_transformed['CentralAir'] == 'N'
            ).astype(int)

            # Electrical
            X_transformed['Electrical_FuseA'] = (
                X_transformed['Electrical'] == 'FuseA'
            ).astype(int)

            X_transformed['Electrical_other'] = (
                (X_transformed['Electrical'] == 'FuseF') | 
                (X_transformed['Electrical'] == 'FuseP') | 
                (X_transformed['Electrical'] == 'Mix')
            ).astype(int)

            # Functional
            X_transformed['HasMajFunctionalDeductions'] = (
                (X_transformed['Functional'] == 'Maj1') | 
                (X_transformed['Functional'] == 'Maj2') | 
                (X_transformed['Functional'] == 'Sev')
            ).astype(int)

            X_transformed['HasMinFunctionalDeductions'] = (
                (X_transformed['Functional'] == 'Mod') | 
                (X_transformed['Functional'] == 'Min1') | 
                (X_transformed['Functional'] == 'Min2')
            ).astype(int)

            # Garage General
            X_transformed['has_garage'] = (
                X_transformed['GarageArea'] > 0
            ).astype(int)

            # GarageType
            X_transformed['GarageType_Detchd'] = (
                X_transformed['GarageType'] == 'Detchd'
            ).astype(int)

            X_transformed['GarageType_BuiltIn'] = (
                X_transformed['GarageType'] == 'BuiltIn'
            ).astype(int)

            X_transformed['GarageType_others'] = (
                (X_transformed['GarageType'] == 'Basement') | 
                (X_transformed['GarageType'] == 'CarPort') | 
                (X_transformed['GarageType'] == '2Types')
            ).astype(int)

            # GarageFinish
            X_transformed['GarageFinish_RFn'] = (
                X_transformed['GarageFinish'] == 'RFn'
            ).astype(int)

            X_transformed['GarageFinish_Fin'] = (
                X_transformed['GarageFinish'] == 'Fin'
            ).astype(int)

            # PavedDrive
            X_transformed['PavedDrive_Y'] = (
                X_transformed['PavedDrive'] == 'Y'
            ).astype(int)

            # Saletype
            X_transformed['SaleType_New'] = (
                X_transformed['SaleType'] == 'New'
            ).astype(int)

            X_transformed['SaleType_COD'] = (
                X_transformed['SaleType'] == 'COD'
            ).astype(int)

            X_transformed['SaleType_others'] = (
                (X_transformed['SaleType'] != 'New') &
                (X_transformed['SaleType'] != 'WD') & 
                (X_transformed['SaleType'] != 'COD')
            ).astype(int)

            # SaleCondition
            X_transformed['SaleCondition_Abnorml'] = (
                X_transformed['SaleCondition'] == 'Abnorml'
            ).astype(int)

            X_transformed['SaleCondition_Partial'] = (
                X_transformed['SaleCondition'] == 'Partial'
            ).astype(int)

            X_transformed['SaleCondition_Family'] = (
                X_transformed['SaleCondition'] == 'Family'
            ).astype(int)

            X_transformed['SaleCondition_others'] = (
                (X_transformed['SaleCondition'] == 'Alloca') | 
                (X_transformed['SaleCondition'] == 'AdjLand')
            ).astype(int)


        ######################################################################
        elif self.model_type == 'xgbtree':

            # MSZoning
            X_transformed['MSZoning_RL'] = (
                X_transformed['MSZoning'] == 'RL'
            ).astype(int)

            X_transformed['MSZoning_RM'] = (
                X_transformed['MSZoning'] == 'RM'
            ).astype(int)

            X_transformed['MSZoning_RH'] = (
                X_transformed['MSZoning'] == 'RH'
            ).astype(int)

            X_transformed['MSZoning_FV'] = (
                X_transformed['MSZoning'] == 'FV'
            ).astype(int)

            # Alley
            X_transformed['has_alley'] = (
                X_transformed['Alley'] != 'none'
            ).astype(int)

            # LotShape
            X_transformed['LotShape_IR1'] = (
                X_transformed['LotShape'] == 'IR1'
            ).astype(int)

            X_transformed['LotShape_IR2+IR3'] = (
                (X_transformed['LotShape'] == 'IR2') | 
                (X_transformed['LotShape'] == 'IR3')
            ).astype(int)

            # LotConfig
            X_transformed['LotConfig_CulDSac'] = (
                X_transformed['LotConfig'] == 'CulDSac'
            ).astype(int)

            X_transformed['LotConfig_Corner'] = (
                X_transformed['LotConfig'] == 'Corner'
            ).astype(int)

            X_transformed['LotConfig_FR2+FR3'] = (
                (X_transformed['LotConfig'] == 'FR2') | 
                (X_transformed['LotConfig'] == 'FR3')
            ).astype(int)

            # LandSlope
            X_transformed['LandSlope_Mod+Sev'] = (
                (X_transformed['LandSlope'] == 'Mod') | 
                (X_transformed['LandSlope'] == 'Sev')
            ).astype(int)

            # Condition1+2
            X_transformed['Condition1_Positive'] = (
                (X_transformed['Condition1'] == 'PosA') | 
                (X_transformed['Condition1'] == 'PosN')
            ).astype(int)

            X_transformed['Condition1_Negative'] = (
                (X_transformed['Condition1'] == 'Artery') | 
                (X_transformed['Condition1'] == 'Feedr')
            ).astype(int)

            X_transformed['Condition1_Railroad'] = (
                (X_transformed['Condition1'] == 'RRNn') | 
                (X_transformed['Condition1'] == 'RRAn') |
                (X_transformed['Condition1'] == 'RRNe') |
                (X_transformed['Condition1'] == 'RRAe')
            ).astype(int)

            # BldgType
            X_transformed['BldgType_TwnhsE'] = (
                X_transformed['BldgType'] == 'TwnhsE'
            ).astype(int)

            X_transformed['BldgType_Twnhs'] = (
                X_transformed['BldgType'] == 'Twnhs'
            ).astype(int)

            X_transformed['BldgType_Duplex'] = (
                X_transformed['BldgType'] == 'Duplex'
            ).astype(int)

            X_transformed['BldgType_2fmCon'] = (
                X_transformed['BldgType'] == '2fmCon'
            ).astype(int)

            # Exterior1st + Exterior2nd
            X_transformed.loc[X_transformed['Exterior1st'].isin(
                ['BrkComm', 'Stone', 'AsphShn', 'ImStucc', 'CBlock']
            ), 'Exterior1st'] = 'Rare'

            X_transformed.loc[X_transformed['Exterior2nd'].isin(
                ['ImStucc', 'Brk Cmn', 'Stone', 'AsphShn', 'Other', 'CBlock']
            ), 'Exterior2nd'] = 'Rare'

            # MasVnrType
            X_transformed['MasVnrType_Stone'] = (
                X_transformed['MasVnrType'] == 'Stone'
            ).astype(int)

            X_transformed['MasVnrType_BrkFace'] = (
                X_transformed['MasVnrType'] == 'BrkFace'
            ).astype(int)

            X_transformed['MasVnrType_BrkCmn'] = (
                X_transformed['MasVnrType'] == 'BrkCmn'
            ).astype(int)

            # Foundation
            X_transformed['Foundation_PConc'] = (
                X_transformed['Foundation'] == 'PConc'
            ).astype(int)

            X_transformed['Foundation_CBlock'] = (
                X_transformed['Foundation'] == 'CBlock'
            ).astype(int)

            X_transformed['Foundation_BrkTil'] = (
                X_transformed['Foundation'] == 'BrkTil'
            ).astype(int)

            X_transformed['Foundation_Slab'] = (
                X_transformed['Foundation'] == 'Slab'
            ).astype(int)

            # BasementGeneral
            X_transformed['has_basement'] = (
                X_transformed['TotalBsmtSF'] > 0
            ).astype(int)

            # BsmtFinType1
            X_transformed['BsmtFinType1_GLQ'] = (
                X_transformed['BsmtFinType1'] == 'GLQ'
            ).astype(int)

            X_transformed['BsmtFinType1_Unf'] = (
                X_transformed['BsmtFinType1'] == 'Unf'
            ).astype(int)

            X_transformed['BsmtFinType1_ALQ'] = (
                X_transformed['BsmtFinType1'] == 'ALQ'
            ).astype(int)

            X_transformed['BsmtFinType1_BLQ'] = (
                X_transformed['BsmtFinType1'] == 'BLQ'
            ).astype(int)

            X_transformed['BsmtFinType1_Rec'] = (
                X_transformed['BsmtFinType1'] == 'Rec'
            ).astype(int)

            # BsmtFinType2
            X_transformed['BsmtFinType2_GLQ'] = (
                X_transformed['BsmtFinType2'] == 'GLQ'
            ).astype(int)

            X_transformed['BsmtFinType2_Unf'] = (
                X_transformed['BsmtFinType2'] == 'Unf'
            ).astype(int)

            X_transformed['BsmtFinType2_ALQ'] = (
                X_transformed['BsmtFinType2'] == 'ALQ'
            ).astype(int)

            X_transformed['BsmtFinType2_BLQ'] = (
                X_transformed['BsmtFinType2'] == 'BLQ'
            ).astype(int)

            X_transformed['BsmtFinType2_Rec'] = (
                X_transformed['BsmtFinType2'] == 'Rec'
            ).astype(int)

            # Heating
            X_transformed['Heating_Rare'] = (
                (X_transformed['Heating'] == 'Floor') |
                (X_transformed['Heating'] == 'Grav') |
                (X_transformed['Heating'] == 'Wall') |
                (X_transformed['Heating'] == 'OthW')
            ).astype(int)

            # CentralAir
            X_transformed['CentralAir_N'] = (
                X_transformed['CentralAir'] == 'N'
            ).astype(int)

            # Functional
            X_transformed['HasMajFunctionalDeductions'] = (
                (X_transformed['Functional'] == 'Maj1') | 
                (X_transformed['Functional'] == 'Maj2') | 
                (X_transformed['Functional'] == 'Sev')
            ).astype(int)

            X_transformed['HasMinFunctionalDeductions'] = (
                (X_transformed['Functional'] == 'Mod') | 
                (X_transformed['Functional'] == 'Min1') | 
                (X_transformed['Functional'] == 'Min2')
            ).astype(int)

            # Garage General
            X_transformed['has_garage'] = (
                X_transformed['GarageArea'] > 0
            ).astype(int)

            # GarageType
            X_transformed['GarageType_Detchd'] = (
                X_transformed['GarageType'] == 'Detchd'
            ).astype(int)

            X_transformed['GarageType_BuiltIn'] = (
                X_transformed['GarageType'] == 'BuiltIn'
            ).astype(int)

            X_transformed['GarageType_others'] = (
                (X_transformed['GarageType'] == 'Basement') | 
                (X_transformed['GarageType'] == 'CarPort') | 
                (X_transformed['GarageType'] == '2Types')
            ).astype(int)

            # GarageFinish
            X_transformed['GarageFinish_RFn'] = (
                X_transformed['GarageFinish'] == 'RFn'
            ).astype(int)

            X_transformed['GarageFinish_Fin'] = (
                X_transformed['GarageFinish'] == 'Fin'
            ).astype(int)

            # PavedDrive
            X_transformed['PavedDrive_Y'] = (
                X_transformed['PavedDrive'] == 'Y'
            ).astype(int)

            # Saletype
            X_transformed['SaleType_New'] = (
                X_transformed['SaleType'] == 'New'
            ).astype(int)

            X_transformed['SaleType_COD'] = (
                X_transformed['SaleType'] == 'COD'
            ).astype(int)

            X_transformed['SaleType_others'] = (
                (X_transformed['SaleType'] != 'New') &
                (X_transformed['SaleType'] != 'WD') & 
                (X_transformed['SaleType'] != 'COD')
            ).astype(int)

            # SaleCondition
            X_transformed['SaleCondition_Abnorml'] = (
                X_transformed['SaleCondition'] == 'Abnorml'
            ).astype(int)

            X_transformed['SaleCondition_Partial'] = (
                X_transformed['SaleCondition'] == 'Partial'
            ).astype(int)

            X_transformed['SaleCondition_Family'] = (
                X_transformed['SaleCondition'] == 'Family'
            ).astype(int)

            X_transformed['SaleCondition_others'] = (
                (X_transformed['SaleCondition'] == 'Alloca') | 
                (X_transformed['SaleCondition'] == 'AdjLand')
            ).astype(int)

            # Pool
            X_transformed['has_pool'] = (
                X_transformed['PoolArea'] > 0
            ).astype(int)

            # 2ndFlr
            X_transformed['has_2floors'] = (
                X_transformed['2ndFlrSF'] > 0
            ).astype(int)

            # Fireplace
            X_transformed['has_fireplace'] = (
                X_transformed['Fireplaces'] > 0
            ).astype(int)

            # Very Large Size flag
            X_transformed['IsVeryLarge'] = (
                X_transformed['GrLivArea'] > 4000
                ).astype(int)

            # Age
            X_transformed['IsVeryNew'] = (
                X_transformed['HomeAge'] < 1
                ).astype(int)
            
            X_transformed['RecentRemod'] = (
                X_transformed['RemodAge'] <= 5
                ).astype(int)
            
            # Ratios
            X_transformed['Living_to_Lot_Ratio'] = np.where(
                X_transformed['LotArea'] > 0,
                X_transformed['GrLivArea'] / X_transformed['LotArea'],
                0
            )

            X_transformed['Bsmt_to_Total_Ratio'] = np.where(
                X_transformed['GrLivArea'] > 0,
                X_transformed['TotalBsmtSF'] / (X_transformed['GrLivArea'] + X_transformed['TotalBsmtSF']),
                0   
            )

        ######################################################################
        elif self.model_type == 'catboost':

            # Garage
            X_transformed['has_garage'] = (
                X_transformed['GarageArea'] > 0
            ).astype(int)

            # Basement
            X_transformed['has_basement'] = (
                X_transformed['TotalBsmtSF'] > 0
            ).astype(int)

            # Pool
            X_transformed['has_pool'] = (
                X_transformed['PoolArea'] > 0
            ).astype(int)

            # 2ndFlr
            X_transformed['has_2floors'] = (
                X_transformed['2ndFlrSF'] > 0
            ).astype(int)

            # Fireplace
            X_transformed['has_fireplace'] = (
                X_transformed['Fireplaces'] > 0
            ).astype(int)

            # Very Large Size flag
            X_transformed['IsVeryLarge'] = (
                X_transformed['GrLivArea'] > 4000
                ).astype(int)

            # Age
            X_transformed['IsNew'] = (
                X_transformed['HomeAge'] <=5
            ).astype(int)
            X_transformed['IsVeryNew'] = (
                X_transformed['HomeAge'] < 1
                ).astype(int)
            X_transformed['RecentRemod'] = (
                X_transformed['RemodAge'] <= 5
                ).astype(int)
            
            # Ratios
            X_transformed['Living_to_Lot_Ratio'] = np.where(
                X_transformed['LotArea'] > 0,
                X_transformed['GrLivArea'] / X_transformed['LotArea'],
                0
            )

            X_transformed['Bsmt_to_Total_Ratio'] = np.where(
                X_transformed['GrLivArea'] > 0,
                X_transformed['TotalBsmtSF'] / (X_transformed['GrLivArea'] + X_transformed['TotalBsmtSF']),
                0   
            )

        return X_transformed
    

class CustomFeatureInteractions(BaseEstimator, TransformerMixin):
    def __init__(self, model_type='ridge'):
        self.model_type = model_type
        pass
    

    def fit(self, X, y=None):
        self.area_mean_ = X['GrLivArea'].mean()
        self.lotarea_mean_ = X['LotArea'].mean()
        self.overallqual_mean_ = X['OverallQual'].mean()

        return self
    

    def transform(self, X, y=None):
        X_transformed = X.copy()

        if self.model_type == 'ridge':
            
            X_transformed['overallqualXkitchenqual'] = X_transformed['OverallQual'] * X_transformed['KitchenQual']


        elif self.model_type == 'lasso':

            X_transformed['overallqualXkitchenqual'] = X_transformed['OverallQual'] * X_transformed['KitchenQual']
                        

        elif self.model_type == 'catboost':

            # qualityXsize interactions
            X_transformed['overallqualXgrlivarea_log'] = X_transformed['OverallQual'] * np.log1p(X_transformed['GrLivArea'])
            X_transformed['overallqualXtotalbsmtarea'] = X_transformed['OverallQual'] * X_transformed['TotalBsmtSF']
            X_transformed['overallqualXgaragearea'] = X_transformed['OverallQual'] * X_transformed['GarageArea']

            # qualityXtime interactions
            X_transformed['overallqualXyearbuilt'] = X_transformed['OverallQual'] * X_transformed['YearBuilt']

            # qualityXcondition interactions
            X_transformed['overallqualXoverallcond'] = X_transformed['OverallQual'] * X_transformed['OverallCond']


        elif self.model_type == 'xgbtree':

            # qualityXsize interactions
            X_transformed['overallqualXgrlivarea_log'] = X_transformed['OverallQual'] * np.log1p(X_transformed['GrLivArea'])
            X_transformed['overallqualXtotalbsmtarea'] = X_transformed['OverallQual'] * X_transformed['TotalBsmtSF']
            X_transformed['overallqualXgaragearea'] = X_transformed['OverallQual'] * X_transformed['GarageArea']

            # qualityXtime interactions
            X_transformed['overallqualXyearbuilt'] = X_transformed['OverallQual'] * X_transformed['YearBuilt']

            # qualityXcondition interactions
            X_transformed['overallqualXoverallcond'] = X_transformed['OverallQual'] * X_transformed['OverallCond']

        
        elif self.model_type == 'lgbm':
            
            # qualityXsize interactions
            X_transformed['overallqualXgrlivarea_log'] = X_transformed['OverallQual'] * np.log1p(X_transformed['GrLivArea'])
            X_transformed['overallqualXtotalbsmtarea'] = X_transformed['OverallQual'] * X_transformed['TotalBsmtSF']
            X_transformed['overallqualXgaragearea'] = X_transformed['OverallQual'] * X_transformed['GarageArea']

            # qualityXtime interactions
            X_transformed['overallqualXyearbuilt'] = X_transformed['OverallQual'] * X_transformed['YearBuilt']

            # qualityXage interactions
            #X_transformed['overallqualXhomeage'] = X_transformed['OverallQual'] * X_transformed['HomeAge']
            #X_transformed['overallqualXremodage'] = X_transformed['OverallQual'] * X_transformed['RemodAge']

            # qualityXcondition interactions
            #X_transformed['overallqualXoverallcond'] = X_transformed['OverallQual'] * X_transformed['OverallCond']

            # garage score
            #X_transformed['garagescore'] = X_transformed['GarageArea'] * X_transformed['GarageQual'] * X_transformed['GarageCond']

            # others
            #X_transformed['overallqualXneighborhood'] = X_transformed['OverallQual'] * X_transformed['Neighborhood']
            
        return X_transformed



class FeatureDropper(BaseEstimator, TransformerMixin):
    def __init__(self, features_to_drop):
        '''
        Initializes the transformer to drop features safely

        Parameters
        ----------
        features_to_drop: list of str
            list of features to drop at the final step of preprocessing
        '''

        self.features_to_drop = features_to_drop

    def fit(self, X, y=None):
        
        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()
        drop_cols = [col for col in self.features_to_drop if col in X_transformed.columns]
        X_transformed = X_transformed.drop(columns=drop_cols)

        return X_transformed
    

class FeatureDropper_(BaseEstimator, TransformerMixin):
    def __init__(self, features_to_drop):
        '''
        Initializes the transformer to drop features safely

        Parameters
        ----------
        features_to_drop: list of str
            list of features to drop at the final step of preprocessing
        '''

        self.features_to_drop = features_to_drop

    def fit(self, X, y=None):
        
        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()
        features_to_drop_lgbm = [f for f in X_transformed.columns if f not in config.important_features]
        X_transformed = X_transformed.drop(columns=features_to_drop_lgbm)

        return X_transformed
    


class LogTargetEncoder(BaseEstimator, TransformerMixin):
    """
    Wrapper for TargetEncoder to perform encoding on log(y) while 
    fitting within an sklearn Pipeline.
    """
    def __init__(self, **kwargs):
        self.encoder = TargetEncoder(**kwargs)


    def fit(self, X, y):
        y_log = np.log1p(y) 
        self.encoder.fit(X, y_log)
        
        return self


    def transform(self, X):
        return self.encoder.transform(X)


    def fit_transform(self, X, y):
        self.fit(X, y)

        return self.transform(X)


class MultiHotEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, feature_pairs, prefixes, drop_values=None):

        self.feature_pairs = feature_pairs
        self.drop_values = drop_values
        self.mlb_mappers = {}
        self.columns_to_drop = []
        self.prefixes = prefixes

    def fit(self, X, y=None):
        self.columns_to_drop = []

        for pair in self.feature_pairs:
            cats = pd.concat([X[col] for col in pair], axis=0)
            cats = cats.dropna()
            if self.drop_values:
                cats = cats[~cats.isin(self.drop_values)]
            
            effective_cats = sorted(pd.unique(cats.astype(str)))

            mlb = MultiLabelBinarizer(classes=effective_cats)
            mlb.fit([[]])

            self.mlb_mappers[tuple(pair)] = mlb
            self.columns_to_drop.extend(pair)
        
        return self
    
    def transform(self, X):
        X_transformed = X.copy()

        for (pair, mlb), prefix in zip(self.mlb_mappers.items(), self.prefixes):
            raw = X_transformed[list(pair)].values.tolist()
            cleaned = []
            vocab = set(mlb.classes_)
            for row in raw:
                labels = []
                for cat in row:
                    if pd.isna(cat):
                        continue
                    if cat in self.drop_values:
                        continue
                    cat_str = str(cat)
                    if cat_str in vocab:
                        labels.append(cat_str)
                cleaned.append(labels)

            arr = mlb.transform(cleaned)
            enc = pd.DataFrame(arr, columns=[f"{prefix}_{cat}" for cat in mlb.classes_],
                               index=X_transformed.index)
                
            X_transformed = pd.concat([X_transformed, enc], axis=1)

        X_transformed = X_transformed.drop(columns=self.columns_to_drop)
        return X_transformed
    

class ProbeHas(BaseEstimator, TransformerMixin):
    def __init__(self, tag, cols):
        self.tag = tag
        self.cols = cols if isinstance(cols, (list, tuple)) else [cols]
    def fit(self, X, y=None):
        Xdf = pd.DataFrame(X)
        missing = [c for c in self.cols if c not in Xdf.columns]
        if missing:
            raise ValueError(f"[{self.tag}] missing columns: {missing}")
        return self
    def transform(self, X, y=None):
        return X


class CastCategoricals(BaseEstimator, TransformerMixin):
    def __init__(self, cat_cols):
        self.cat_cols = cat_cols

    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_transformed = X.copy()
        for cat in self.cat_cols:
            if cat in X_transformed.columns:
                X_transformed[cat] = X_transformed[cat].astype('category')

        return X_transformed