# 与门
def AND(x1,x2):
    w1,w2 ,theta = 0.5,0.5,0.7
    res = w1 * x1 + w2 * x2
    if res <= theta:
        return 0
    else:
        return 1

# 测试
print(AND(0,0))
print(AND(1,0))
print(AND(0,1))
print(AND(1,1))
