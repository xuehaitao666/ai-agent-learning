import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,SGDRegressor
from sklearn.metrics import mean_squared_error # 均方误差

# 1.加载数据集
dataset = pd.read_csv("C:\\Users\\xuehaitao\\Desktop\\ai agent学习\\ml_learning\\data\\advertising.csv")
dataset.drop(dataset.columns[0], axis=1, inplace=True)
dataset.dropna(inplace=True)

# 2.划分数据集
X = dataset.drop("Sales", axis=1)
y = dataset["Sales"]
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42)
# print(X_train.shape)

# 3.特征转换，标准化处理
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4.创建模型
model_lr = LinearRegression()
model_sgd = SGDRegressor()

# 5.训练模型
# 5.1 正规方程法
model_lr.fit(X_train,y_train)
print(model_lr.coef_)
print(model_lr.intercept_)


# 5.2 SGD
model_sgd.fit(X_train,y_train)
print(model_sgd.coef_)
print(model_sgd.intercept_)

# 6.验证
y_pred1 = model_lr.predict(X_test)
y_pred2 = model_sgd.predict(X_test)

# 7.使用评价指标评价模型
print(mean_squared_error(y_test,y_pred1))
print(mean_squared_error(y_test,y_pred2))
print(model_lr.score(X_test,y_test))
print(model_sgd.score(X_test,y_test))