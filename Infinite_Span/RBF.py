# RBF.py
# Created: Chengpeng Liu
# Calls: None
# Called: None
# Note: 采用RBF对无限展长机翼转捩位置进行建模

# Imports
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import Rbf

# 读取.csv文件
df = pd.read_csv('../dataset.csv', encoding='gbk')
filtered_data = df[df.iloc[:, 0].isin([20, 21, 22, 23, 24])]
data_columns = filtered_data.iloc[:, [0, 1, 2, 4, 5, 6, 7, 8, 9]]

# 将第一列的序号值映射为后掠角
sweep_map = {20: 35, 21: 38, 22: 40, 23: 42, 24: 45}
data_columns.iloc[:, 0] = data_columns.iloc[:, 0].map(sweep_map)

# 对特征进行Z-score归一化
scaler = StandardScaler()
features = data_columns.values.astype(np.float32)
features[:, :-4] = scaler.fit_transform(features[:, :-4])
dataset = features

r2_list = []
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
    print("进行第 {} 次训练和测试".format(i + 1))
    random_state = 40 + i

    # 划分训练集和测试集
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.1, random_state=random_state)
    train_x = train_dataset[:, :-4]
    train_y = train_dataset[:, -1]
    test_x = test_dataset[:, :-4]
    test_y = test_dataset[:, -1]

    # 训练RBF模型
    rbf_model = Rbf(*train_x.T, train_y, function='linear')
    test_pred = rbf_model(*test_x.T)
    test_r2 = r2_score(test_y, test_pred)
    print("测试集R²: {:.6f}".format(test_r2))
    
    r2_list.append(test_r2)

# 保存R2分数到文件
np.savetxt('RBF.dat', np.array(r2_list, dtype=np.float32), fmt='%.6f') 