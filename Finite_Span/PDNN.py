# PDNN.py
# Created: Chengpeng Liu
# Calls: None
# Called: None
# Note: 采用PDNN对有限展长机翼转捩位置进行建模

#-----------------------------------------------------------------------------------------
# Imports
#-----------------------------------------------------------------------------------------

import torch
import pandas as pd
import numpy as np
import torch.nn as nn

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

#-----------------------------------------------------------------------------------------
# Data Loading
#-----------------------------------------------------------------------------------------

# Read .csv file
df = pd.read_csv('../../dataset.csv')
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

def create_inputs(H, Ma):
    """
    Create inputs for the model based on altitude (H) and Mach number (Ma).

    Parameters
    ----------
    H : array-like
        Altitude values.
    Ma : array-like
        Mach number values.

    Returns
    -------
    V : ndarray
        Velocity array.
    dynamic_pressure : ndarray
        Dynamic pressure array.
    """
    h_list = [6000, 7000, 8000, 9000, 10000, 11000, 12000]
    rho_list = [0.659697, 0.589501, 0.525168, 0.466348, 0.412707, 0.363918, 0.310828]
    c_list = [316.428, 312.274, 308.063, 303.793, 299.463, 295.070, 295.070]

    # Map H to indices in h_list
    h_to_idx = {h: i for i, h in enumerate(h_list)}
    idx = np.array([h_to_idx.get(h, -1) for h in H])

    rho = np.array([rho_list[i] if i != -1 else np.nan for i in idx])
    c = np.array([c_list[i] if i != -1 else np.nan for i in idx])

    V = Ma * c
    dynamic_pressure = rho * V**2

    return V, dynamic_pressure

# Use the third and second columns of data_columns as input
num = data_columns.iloc[:, 0].values
H = data_columns.iloc[:, 2].values
Ma = data_columns.iloc[:, 1].values

V, dynamic_pressure = create_inputs(H, Ma)

# Add results as new columns
data_columns['V'] = V
data_columns['dynamic_pressure'] = dynamic_pressure

# Build input-output matrix
dataset = data_columns[['V', data_columns.columns[0], data_columns.columns[1], data_columns.columns[3],
                        data_columns.columns[4], data_columns.columns[9], data_columns.columns[10], data_columns.columns[11],
                        data_columns.columns[5], data_columns.columns[6], 
                        data_columns.columns[7], data_columns.columns[8]]].values

# Check for np.nan
if np.isnan(dataset).any():
    raise ValueError("Error: dataset contains np.nan values. Please check your data preprocessing.")

# Min-max normalization for first five columns
scaler = MinMaxScaler()
dataset[:, :-4] = scaler.fit_transform(dataset[:, :-4])
dataset = torch.tensor(dataset, dtype=torch.float32)

class DNN(nn.Module):
    """
    Deep Neural Network model.

    Architecture
    ------------
    Input: 8 features
    Layers: [32, 64, 128, 64, 32]
    Output: 4 features

    Methods
    -------
    forward(x)
        Forward pass.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.

    Returns
    -------
    torch.Tensor
        Output tensor.
    """
    def __init__(self):
        super(DNN, self).__init__()
        self.fc1 = nn.Linear(8, 32)
        self.fc2 = nn.Linear(32, 64)
        self.fc3 = nn.Linear(64, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 32)
        self.fc6 = nn.Linear(32, 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.relu(self.fc4(x))
        x = self.relu(self.fc5(x))
        x = self.fc6(x)
        return x

#-----------------------------------------------------------------------------------------
# Random Forest Classifier and DNN Training
#-----------------------------------------------------------------------------------------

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
    print("进行第 {} 次训练和测试".format(i + 1))

    # Split train and test sets
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.1, random_state=random_state)
    train_x = train_dataset[:, :-4]
    train_y = train_dataset[:, -4:]
    test_x = test_dataset[:, :-4]
    test_y = test_dataset[:, -4:]

    # Get labels for classification
    y_train_raw = train_y[:, -2]
    y_train = (y_train_raw >= 0.25).to(torch.int)
    y_test_raw = test_y[:, -2]
    y_test = (y_test_raw >= 0.25).to(torch.int)

    # Convert to numpy arrays
    X_train = train_x.numpy()
    X_test = test_x.numpy()
    y_train_np = y_train.numpy()
    y_test_np = y_test.numpy()

    # Train Random Forest classifier
    rf_clf = RandomForestClassifier()
    rf_clf.fit(X_train, y_train_np)

    # Predict
    y_pred = rf_clf.predict(X_test)

    # Evaluate classifier
    acc = accuracy_score(y_test_np, y_pred)
    print("Random Forest Accuracy:", acc)
    # print("Classification Report:\n", classification_report(y_test_np, y_pred))

    #-----------------------------------------------------------------------------------------
    # Train DNN for y=0 class
    #-----------------------------------------------------------------------------------------

    print("训练神经网络模型0")
    test_y_list = []
    pred_y_list = []

    # Select samples with label 0
    train_zero_idx = (y_train == 0)
    test_zero_idx = (y_test == 0)

    train_zero_x = train_x[train_zero_idx]
    train_zero_y = train_y[train_zero_idx]
    test_zero_x = test_x[test_zero_idx]
    test_zero_y = test_y[test_zero_idx]

    train_dataset = TensorDataset(train_zero_x, train_zero_y)
    test_dataset = TensorDataset(test_zero_x, test_zero_y)

    train_loader = DataLoader(dataset=train_dataset, batch_size=96, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=48, shuffle=False)

    model0 = DNN()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model0.parameters(), lr=0.0001)

    MODEL_PREDICT = False
    num_epochs  = 2000
    best_loss = 500
    if MODEL_PREDICT:
        model0.load_state_dict(torch.load('dnn_model' + str(i) + '.pth', weights_only=True))
    else:
        loss_list = []
        for epoch in range(num_epochs):
            for inputs, targets in train_loader:
                optimizer.zero_grad()
                outputs = model0(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            
            loss_list.append(loss.item())
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model0.state_dict(), 'dnn_model' + str(i) + '.pth')
            
            if epoch % 500 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.9f}')

    # Predict for y=0 class
    model0.eval()
    with torch.no_grad():
        predictions = []
        for inputs, targets in test_loader:
            outputs = model0(inputs)
            predictions.append(outputs)
        predictions = torch.cat(predictions, dim=0)

    test_y_list.append(test_zero_y[:, -2])
    pred_y_list.append(predictions[:, -2])

    #-----------------------------------------------------------------------------------------
    # Train DNN for y=1 class
    #-----------------------------------------------------------------------------------------

    print("训练神经网络模型1")
    train_one_idx = (y_train == 1)
    test_one_idx = (y_test == 1)

    train_one_x = train_x[train_one_idx]
    train_one_y = train_y[train_one_idx]
    test_one_x = test_x[test_one_idx]
    test_one_y = test_y[test_one_idx]

    train_dataset = TensorDataset(train_one_x, train_one_y)
    test_dataset = TensorDataset(test_one_x, test_one_y)

    train_loader = DataLoader(dataset=train_dataset, batch_size=96, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=48, shuffle=False)

    model1 = DNN()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model1.parameters(), lr=0.0001)

    MODEL_PREDICT = False
    num_epochs  = 2000
    best_loss = 500
    if MODEL_PREDICT:
        model1.load_state_dict(torch.load('dnn_model' + str(i) + '.pth', weights_only=True))
    else:
        loss_list = []
        for epoch in range(num_epochs):
            for inputs, targets in train_loader:
                optimizer.zero_grad()
                outputs = model1(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            
            loss_list.append(loss.item())
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model1.state_dict(), 'dnn_model' + str(i) + '.pth')
            
            if epoch % 500 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.9f}')

    # Predict for y=1 class
    model1.eval()
    with torch.no_grad():
        predictions = []
        for inputs, targets in test_loader:
            outputs = model1(inputs)
            predictions.append(outputs)
        predictions = torch.cat(predictions, dim=0)

    test_y_list.append(test_one_y[:, -2])
    pred_y_list.append(predictions[:, -2])

    #-----------------------------------------------------------------------------------------
    # Evaluate overall model performance
    #-----------------------------------------------------------------------------------------
    all_test_y = torch.cat(test_y_list, dim=0)
    all_pred_y = torch.cat(pred_y_list, dim=0)
    r2 = r2_score(all_test_y.numpy(), all_pred_y.numpy())
    rmse = root_mean_squared_error(all_test_y.numpy(), all_pred_y.numpy())
    print("R2:", r2, "RMSE:", rmse)
    r2_list.append(r2)
    rmse_list.append(rmse)

np.savetxt('PDNN_r2.dat', r2_list)
np.savetxt('PDNN_rmse.dat', rmse_list)