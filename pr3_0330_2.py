import numpy as np
import pickle
from dataset.mnist import load_mnist

# 학습용 이미지, 학습용 정답, 테스트 이미지, 테스트 정답
(x_train, t_train), (x_test, t_test) = load_mnist(
    normalize=True, flatten=True, one_hot_label=False
)

with open("3_week_sample_weight_minist.pkl", "rb") as f: # c.f) read 바이너리
    network = pickle.load(f)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x): # e^a / sum(e^a)
    c = np.max(x)
    exp_a = np.exp(x-c)
    sum_exp_a = np.sum(exp_a)
    y = exp_a / sum_exp_a
    return y

def predict(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)

    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)

    a3 = np.dot(z2, W3) + b3
    y = softmax(a3) # 0~1사이 확률로

    return y

batch_size = 100
accuracy_cnt = 0

for i in range(0, len(x_test), batch_size):
    x_batch = x_test[i:i+batch_size]
    t_batch = t_test[i:i+batch_size]

    y_batch = predict(network, x_batch)
    p = np.argmax(y_batch, axis=1)

    accuracy_cnt += np.sum(p == t_batch)

accuracy = accuracy_cnt / len(x_test)

print("Accuracy:", accuracy)