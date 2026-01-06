# SVM.py
# Created: Chengpeng Liu
# Calls: None
# Called: None
# Note: 采用SVM对有限展长机翼转捩位置进行建模

#-----------------------------------------------------------------------------------------
# Imports
#-----------------------------------------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR

#-----------------------------------------------------------------------------------------
# 数据加载与预处理
#-----------------------------------------------------------------------------------------

# 读取数据集
df = pd.read_csv('../dataset.csv')
# 过滤指定机翼编号的数据
filtered_data = df[df.iloc[:, 0].isin([1, 2, 4, 5, 8, 10, 12, 17])]
# 选取相关特征列
data_columns = filtered_data.iloc[:, [0, 1, 2, 4, 5, 6, 7, 8, 9]]

# 补充机翼参数信息
data_columns.loc[data_columns.iloc[:, 0] == 1, ['lambda', 'eta', 'X']] = [1.364, 0.42, 40.00]
data_columns.loc[data_columns.iloc[:, 0] == 2, ['lambda', 'eta', 'X']] = [1.504, 0.35, 42.65]
data_columns.loc[data_columns.iloc[:, 0] == 4, ['lambda', 'eta', 'X']] = [1.419, 0.39, 41.34]
data_columns.loc[data_columns.iloc[:, 0] == 5, ['lambda', 'eta', 'X']] = [1.399, 0.40, 41.00]
data_columns.loc[data_columns.iloc[:, 0] == 8, ['lambda', 'eta', 'X']] = [1.341, 0.43, 39.97]
data_columns.loc[data_columns.iloc[:, 0] == 10, ['lambda', 'eta', 'X']] = [1.286, 0.46, 38.91]
data_columns.loc[data_columns.iloc[:, 0] == 12, ['lambda', 'eta', 'X']] = [1.219, 0.50, 37.45]
data_columns.loc[data_columns.iloc[:, 0] == 17, ['lambda', 'eta', 'X']] = [1.800, 0.23, 46.15]

# 构建输入输出矩阵，明确列名避免混淆
selected_columns = [
    'lambda', 'eta', 'X', 
    data_columns.columns[1], data_columns.columns[2], data_columns.columns[3], 
    data_columns.columns[4], data_columns.columns[5], data_columns.columns[6], 
    data_columns.columns[7], data_columns.columns[8]
]
dataset = data_columns[selected_columns].values

# 检查数据是否包含缺失值
if np.isnan(dataset).any():
    raise ValueError("Error: dataset contains np.nan values. Please check your data preprocessing.")

# 对前五列特征进行归一化处理
scaler = MinMaxScaler()
dataset[:, :-4] = scaler.fit_transform(dataset[:, :-4])

#-----------------------------------------------------------------------------------------
# SVM建模与评估
#-----------------------------------------------------------------------------------------

r2_list = []
rmse_list = []
for i in range(10):
    """
    循环进行10次训练和测试，每次使用不同的随机种子划分数据集。

    Parameters
    ----------
    i : int
        当前循环次数

    Returns
    -------
    None
    """
    random_state = 40 + i
    print(f'Iteration {i+1}')

    # 划分训练集和测试集
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.1, random_state=random_state)
    train_x = train_dataset[:, :-4]  # 输入特征
    train_y = train_dataset[:, -1]   # 输出标签
    test_x = test_dataset[:, :-4]
    test_y = test_dataset[:, -1]

    # 训练SVM回归模型
    svm_model = SVR(kernel='rbf')
    svm_model.fit(train_x, train_y)

    # 测试集预测
    y_pred = svm_model.predict(test_x)

    # 计算R2分数和均方根误差（RMSE）
    r2 = r2_score(test_y, y_pred)
    rmse = np.sqrt(np.mean((y_pred - test_y) ** 2))
    print(f'R2 Score: {r2:.4f}, RMSE: {rmse:.4f}')

    r2_list.append(r2)
    rmse_list.append(rmse)

#-----------------------------------------------------------------------------------------
# 保存结果
#-----------------------------------------------------------------------------------------

np.savetxt('SVM_r2.dat', r2_list)
np.savetxt('SVM_rmse.dat', rmse_list)