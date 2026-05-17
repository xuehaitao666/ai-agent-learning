import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split # 划分训练集和测试集
from sklearn.preprocessing import PolynomialFeatures # 构建多项式特征
from sklearn.linear_model import LinearRegression  # 线性回归模型
from sklearn.metrics import mean_squared_error # 均方误差

plt.rcParams['font.sans-serif'] = ['KaiTi']
plt.rcParams['axes.unicode_minus'] = False

# 1.构建数据
X = np.linspace(-3,3 , 300).reshape(-1,1)
y = np.sin(X) + np.random.uniform(low=-0.5,high=0.5,size=300).reshape(-1,1)

# print(X.shape)
# print(y.shape)

# 画出散点图
fig, ax = plt.subplots(1,3,figsize=(15,4))
ax[0].scatter(X, y, color='y')
ax[1].scatter(X, y, color='y')
ax[2].scatter(X, y, color='y')

# plt.show()


# 2.划分数据集
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3.定义线性回归模型
model = LinearRegression()

# 4.分三种情况，分别进行训练和测试

# 4.1 欠拟合（一条直线）
x_train1 = x_train
y_train1 = y_train
model.fit(x_train1, y_train1)

# 查看训练后的模型参数
print(model.coef_)
print(model.intercept_)


ax[0].plot(X,model.predict(X), color='red')


# 测试
y_pred1 = model.predict(x_test)
# 计算误差：训练误差和测试误差
test_loss1 = mean_squared_error(y_test, y_pred1)
train_loss1 = mean_squared_error(y_train, model.predict(x_train1))

ax[0].text(-3,1,f"测试误差:{test_loss1:.4f}")
ax[0].text(-3,1.3,f"测试误差:{train_loss1:.4f}")




# 4.2 恰好拟合（5次曲线）
ploy5 = PolynomialFeatures(degree=5)

x_train2 = ploy5.fit_transform(x_train)
x_test2 = ploy5.transform(x_test)

model.fit(x_train2, y_train)

# 查看训练后的模型参数
print(model.coef_)
print(model.intercept_)


ax[1].plot(X,model.predict(ploy5.fit_transform(X)), color='red')


# 测试
y_pred2 = model.predict(x_test2)
# 计算误差：训练误差和测试误差
test_loss2 = mean_squared_error(y_test, y_pred2)
train_loss2 = mean_squared_error(y_train, model.predict(x_train2))

ax[0].text(-3,1,f"测试误差:{test_loss2:.4f}")
ax[0].text(-3,1.3,f"测试误差:{train_loss2:.4f}")


plt.show()




