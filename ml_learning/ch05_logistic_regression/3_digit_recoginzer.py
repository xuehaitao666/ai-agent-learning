import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression # 逻辑回归模型
from sklearn.preprocessing import MinMaxScaler

dataset = pd.read_csv('C:\\Users\\xuehaitao\\Desktop\\ai agent学习\\ml_learning\\data\\train.csv')

# 2.划分数据集
X = dataset.drop('label', axis=1)
y = dataset['label']
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 42)
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

# digit = x_train.iloc[10,:].values.reshape(28,28)
# plt.imshow(digit, cmap = 'gray')
# plt.show()

# 3.特征工程
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 4.定义模型
model = LogisticRegression(max_iter=500)

model.fit(x_train, y_train)

accuracy = model.score(x_test, y_test)
print(accuracy)


digit = x_test[123]
pred = model.predict(digit.reshape(1, -1))
print(pred)
print(y_test.iloc[123])

plt.imshow(digit.reshape(28, 28), cmap='gray')
plt.show()
