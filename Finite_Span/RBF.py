# RBF.py
# Created: Chengpeng Liu
# Calls: None
# Called: None
# Note: 采用RBF对有限展长机翼转捩位置进行建模

#-----------------------------------------------------------------------------------------
# Imports
#-----------------------------------------------------------------------------------------

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
from scipy.interpolate import Rbf

#-----------------------------------------------------------------------------------------
# Load Data
#-----------------------------------------------------------------------------------------

# Read .csv file
df = pd.read_csv('../dataset.csv')
filtered_data = df[
    df.iloc[:, 0].isin([1, 2, 4, 5, 8, 10, 12, 17])
]
data_columns = filtered_data.iloc[:, [0, 1, 2, 4, 5, 6, 7, 8, 9]]

# Supplement planform shape information
data_columns.loc[data_columns.iloc[:, 0] == 1, ['lambda', 'eta', 'X']] = [1.364, 0.42, 40.00]
data_columns.loc[data_columns.iloc[:, 0] == 2, ['lambda', 'eta', 'X']] = [1.504, 0.35, 42.65]
data_columns.loc[data_columns.iloc[:, 0] == 4, ['lambda', 'eta', 'X']] = [1.419, 0.39, 41.34]
data_columns.loc[data_columns.iloc[:, 0] == 5, ['lambda', 'eta', 'X']] = [1.399, 0.40, 41.00]
data_columns.loc[data_columns.iloc[:, 0] == 8, ['lambda', 'eta', 'X']] = [1.341, 0.43, 39.97]
data_columns.loc[data_columns.iloc[:, 0] == 10, ['lambda', 'eta', 'X']] = [1.286, 0.46, 38.91]
data_columns.loc[data_columns.iloc[:, 0] == 12, ['lambda', 'eta', 'X']] = [1.219, 0.50, 37.45]
data_columns.loc[data_columns.iloc[:, 0] == 17, ['lambda', 'eta', 'X']] = [1.800, 0.23, 46.15]

# Build input-output matrix
# Specify required column names to avoid index confusion
selected_columns = [
    'lambda', 'eta', 'X', 
    data_columns.columns[1], data_columns.columns[2], data_columns.columns[3], 
    data_columns.columns[4], data_columns.columns[5], data_columns.columns[6], 
    data_columns.columns[7], data_columns.columns[8]
]
dataset = data_columns[selected_columns].values

# Check for np.nan
if np.isnan(dataset).any():
    raise ValueError("Error: dataset contains np.nan values. Please check your data preprocessing.")

# Min-max normalization for first five columns
scaler = MinMaxScaler()
dataset[:, :-4] = scaler.fit_transform(dataset[:, :-4])

r2_list = []
rmse_list = []
for i in range(10):
    """
    Loop for 10 rounds of training and testing, each time using a different random seed to split the dataset.

    Parameters
    ----------
    i : int
        Current loop index.

    Returns
    -------
    None
    """
    random_state = 40 + i
    print(f'Iteration {i+1}')

    # Split train and test sets
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.1, random_state=random_state)
    train_x = train_dataset[:, :-4]
    train_y = train_dataset[:, -2]
    test_x = test_dataset[:, :-4]
    test_y = test_dataset[:, -2]

    # Train RBF model
    rbf_model = Rbf(*train_x.T, train_y, function='linear')
    test_pred = rbf_model(*test_x.T)
    test_r2 = r2_score(test_y, test_pred)
    test_rmse = np.sqrt(np.mean((test_y - test_pred) ** 2))
    print(f'Test RMSE: {test_rmse:.4f}, Test R²: {test_r2:.4f}')

    r2_list.append(test_r2)
    rmse_list.append(test_rmse)

# Save R2 and RMSE scores to file
np.savetxt('RBF_r2.dat', np.array(r2_list))
np.savetxt('RBF_rmse.dat', np.array(rmse_list))