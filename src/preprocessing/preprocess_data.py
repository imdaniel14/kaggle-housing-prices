import os
import pandas as pd
import numpy as np

from src import config
from src.pipeline.build_pipeline import build_preprocessing_pipeline
from sklearn.preprocessing import PowerTransformer


raw_data = pd.read_csv(config.raw_data_path)

np.seterr(over='raise')

X_train = raw_data.drop(columns=config.target)
y_train = raw_data[config.target]

preprocessing_pipeline = build_preprocessing_pipeline()
target_transformer = PowerTransformer(method='box-cox', standardize=False)

X_train_processed = preprocessing_pipeline.fit_transform(X_train, y_train)
y_train_processed = target_transformer.fit_transform(np.reshape(y_train, (-1,1)))

y_train_processed.columns=['SalePrice']

processed_data = pd.concat([X_train_processed, y_train_processed], axis=1)

file_name = 'processed_train_data.csv'
processed_data.to_csv(os.path.join(config.processed_data_dir, file_name), index=False)