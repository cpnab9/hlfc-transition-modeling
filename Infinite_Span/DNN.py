# DNN.py
# Created: Chengpeng Liu
# Calls: None
# Called: None
# Note: 采用DNN对无限展长机翼转捩位置进行建模

# imports
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score

# 定义DNN模型
class DNN(nn.Module):
    """
    多层前馈神经网络（DNN）

    Parameters
    ----------
    None

    Attributes
    ----------
    fc1 : nn.Linear
        第一层全连接层，输入特征数为5，输出为64
    fc2 : nn.Linear
        第二层全连接层，输入64，输出128
    fc3 : nn.Linear
        第三层全连接层，输入128，输出64
    fc4 : nn.Linear
        输出层，输入64，输出2
    relu : nn.ReLU
        激活函数
    """
    def __init__(self):
        super(DNN, self).__init__()
        self.fc1 = nn.Linear(5, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        前向传播

        Parameters
        ----------
        x : torch.Tensor
            输入张量

        Returns
        -------
        torch.Tensor
            输出张量
        """
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

if __name__ == "__main__":
    # 读取.csv文件
    df = pd.read_csv('../dataset.csv', encoding='gbk')
    filtered_data = df[df.iloc[:, 0].isin([20, 21, 22, 23, 24])]
    data_columns = filtered_data.iloc[:, [0, 1, 2, 4, 5, 6, 7, 8, 9]]

    # 将第一列的序号值映射为后掠角
    sweep_map = {20: 35, 21: 38, 22: 40, 23: 42, 24: 45}
    data_columns.iloc[:, 0] = data_columns.iloc[:, 0].map(sweep_map)

    # 对输入进行Min-Max归一化
    scaler = MinMaxScaler()
    data_columns.iloc[:, :-4] = scaler.fit_transform(data_columns.iloc[:, :-4])
    dataset = torch.tensor(data_columns.values.astype(np.float32))

    r2_l = []
    r2_u = []

    for i in range(10):
        random_state = 40 + i
        print("进行第 {} 次训练和测试".format(i + 1))
        
        # 划分训练集和测试集
        train_dataset, test_dataset = train_test_split(dataset, test_size=0.1, random_state=random_state)
        train_x = train_dataset[:, :-4]
        train_y = train_dataset[:, -2:]
        test_x = test_dataset[:, :-4]
        test_y = test_dataset[:, -2:]

        # 创建TensorDataset
        train_dataset = TensorDataset(train_x, train_y)
        test_dataset = TensorDataset(test_x, test_y)

        # 创建DataLoader
        train_loader = DataLoader(dataset=train_dataset, batch_size=48, shuffle=True)
        test_loader = DataLoader(dataset=test_dataset, batch_size=48, shuffle=False)

        # 实例化模型、定义损失函数和优化器
        model = DNN()
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # 训练模型
        MODEL_PREDICT = False
        num_epochs = 2000
        best_loss = 1000
        if MODEL_PREDICT:
            # 加载已保存的模型参数
            model.load_state_dict(torch.load('dnn_model.pth', weights_only=True))
        else:
            for epoch in range(num_epochs):
                for inputs, targets in train_loader:
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                
                if loss.item() < best_loss:
                    # 保存当前最优模型参数
                    best_loss = loss.item()
                    torch.save(model.state_dict(), 'dnn_model.pth')
                
                if epoch % 200 == 0:
                    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.9f}')

        # 预测
        model.eval()
        with torch.no_grad():
            predictions = []
            for inputs, targets in test_loader:
                outputs = model(inputs)
                predictions.append(outputs)
            predictions = torch.cat(predictions, dim=0)

        # 按列计算输出的R2分数
        r2_u.append(r2_score(test_y[:, 0].numpy(), predictions[:, 0].numpy()))
        r2_l.append(r2_score(test_y[:, 1].numpy(), predictions[:, 1].numpy()))

    # 保存R2分数到文件
    np.savetxt('DNNl.dat', r2_l)
    np.savetxt('DNNu.dat', r2_u)