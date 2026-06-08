# coding: utf-8
import sys, os
# 지금 실행 중인 파일이 있는 폴더를 import 경로에 추가
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from dataset.mnist import load_mnist
from common.functions import softmax, cross_entropy_error


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_grad(x):
    return sigmoid(x) * (1 - sigmoid(x))


class TwoLayerNet:

    def __init__(self, input_size, hidden_size, output_size):
        self.params = {}

        self.params['W1'] = 0.01 * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)

        self.params['W2'] = 0.01 * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

    def predict(self, x):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']

        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)

        return y

    def loss(self, x, t):
        y = self.predict(x)
        return cross_entropy_error(y, t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)

        return np.sum(y == t) / float(x.shape[0])

    def gradient(self, x, t):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']

        grads = {}
        batch_num = x.shape[0]

        # forward
        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)

        # backward
        dy = (y - t) / batch_num

        grads['W2'] = np.dot(z1.T, dy)
        grads['b2'] = np.sum(dy, axis=0)

        da1 = np.dot(dy, W2.T)
        dz1 = sigmoid_grad(a1) * da1

        grads['W1'] = np.dot(x.T, dz1)
        grads['b1'] = np.sum(dz1, axis=0)

        return grads


# MNIST 데이터 로드
(x_train, t_train), (x_test, t_test) = load_mnist(
    normalize=True,
    one_hot_label=True
)


# 하이퍼파라미터
iters_num = 10000
batch_size = 200
learning_rate = 0.05

train_size = x_train.shape[0]


network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

for i in range(iters_num):

    # 미니배치 획득 전체 6만개 중 200개 렌덤 선택
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    # gradient 계산
    grad = network.gradient(x_batch, t_batch)

    # 파라미터 업데이트
    # 각 파라미터들을 기울기 반대방향으로 조금씩 이동
    for key in ('W1', 'b1', 'W2', 'b2'):
        network.params[key] -= learning_rate * grad[key]


    # 학습 경과 기록
    if i % 1000 == 0:
        loss = network.loss(x_batch, t_batch)
        print(f"iteration {i}: loss = {loss:.4f}")


# 정확도 출력
test_acc = network.accuracy(x_test, t_test)
print("\nTest Accuracy:", test_acc)