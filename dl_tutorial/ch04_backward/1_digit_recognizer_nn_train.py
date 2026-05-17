import numpy as np
import matplotlib.pyplot as plt
from common.gradient import numerical_gradient
from two_layer_net import TwoLayerNet # 模型，两层
from common.load_data import get_data # 获取数据

# 1.获取数据
x_train, x_test, t_train, t_test = get_data()
print(x_train.shape, x_test.shape, t_train.shape, t_test.shape)


# 2.定义模型
network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

# 3.设置超参数
lr = 0.1
batch_size = 100
num_epochs = 10

# 计算总迭代次数
n = x_train.shape[0] # 训练集样本总数
iters_per_epoch = np.ceil(n/batch_size)
iters_num = int(iters_per_epoch * num_epochs)

train_loss_list = []    # 保存训练误差
train_acc_list = []     # 保存训练过程中的准确率
test_acc_list = []      # 保存epoch测试集准确率
# 4. 循环迭代,用梯度下降法训练模型
for i in range(iters_num):
    # 4.1随机选择批数据
    batch_index = np.random.choice(n, batch_size)
    x_batch = x_train[batch_index]
    t_batch = t_train[batch_index]
    # 4.2 计算梯度
    # grads = network.numerical_gradient(x_batch, t_batch)
    grads = network.gradient(x_batch, t_batch)
    # 4.3 更新参数
    for key in network.params.keys():
        network.params[key] -= lr * grads[key]
    # 计算当前训练损失
    this_loss = network.loss(x_batch, t_batch)
    train_loss_list.append(this_loss)
    # print("loss: ", this_loss)
    # 成一个轮次，打印准确率
    if i % iters_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print("loss: ", this_loss)
        print("train_acc: ", train_acc)
        print("test_acc: ", test_acc)


# 画图
plt.plot(train_acc_list, label="train_acc")
plt.plot(test_acc_list, label="test_acc")
plt.legend()
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.show()



