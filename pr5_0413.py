# coding: utf-8
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from common.functions import softmax, cross_entropy_error


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_grad(x):
    s = sigmoid(x)
    return s * (1 - s)

def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    grad = np.zeros_like(x)
    grad[x > 0] = 1
    return grad


class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size, activation='sigmoid'):
        self.params = {}
        self.activation = activation

        self.params['W1'] = 0.01 * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)

        self.params['W2'] = 0.01 * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

    def _activate(self, x):
        if self.activation == 'sigmoid':
            return sigmoid(x)
        elif self.activation == 'relu':
            return relu(x)

    def _activate_grad(self, x):
        if self.activation == 'sigmoid':
            return sigmoid_grad(x)
        elif self.activation == 'relu':
            return relu_grad(x)

    def predict(self, x):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']

        a1 = np.dot(x, W1) + b1
        z1 = self._activate(a1)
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
        z1 = self._activate(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)

        # backward
        dy = (y - t) / batch_num

        grads['W2'] = np.dot(z1.T, dy)
        grads['b2'] = np.sum(dy, axis=0)

        da1 = np.dot(dy, W2.T)
        dz1 = self._activate_grad(a1) * da1

        grads['W1'] = np.dot(x.T, dz1)
        grads['b1'] = np.sum(dz1, axis=0)

        return grads


class ThreeLayerNet:
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, activation='sigmoid'):
        self.params = {}
        self.activation = activation

        self.params['W1'] = 0.01 * np.random.randn(input_size, hidden_size1)
        self.params['b1'] = np.zeros(hidden_size1)

        self.params['W2'] = 0.01 * np.random.randn(hidden_size1, hidden_size2)
        self.params['b2'] = np.zeros(hidden_size2)

        self.params['W3'] = 0.01 * np.random.randn(hidden_size2, output_size)
        self.params['b3'] = np.zeros(output_size)

    def _activate(self, x):
        if self.activation == 'sigmoid':
            return sigmoid(x)
        elif self.activation == 'relu':
            return relu(x)

    def _activate_grad(self, x):
        if self.activation == 'sigmoid':
            return sigmoid_grad(x)
        elif self.activation == 'relu':
            return relu_grad(x)

    def predict(self, x):
        W1, W2, W3 = self.params['W1'], self.params['W2'], self.params['W3']
        b1, b2, b3 = self.params['b1'], self.params['b2'], self.params['b3']

        a1 = np.dot(x, W1) + b1
        z1 = self._activate(a1)

        a2 = np.dot(z1, W2) + b2
        z2 = self._activate(a2)

        a3 = np.dot(z2, W3) + b3
        y = softmax(a3)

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
        W1, W2, W3 = self.params['W1'], self.params['W2'], self.params['W3']
        b1, b2, b3 = self.params['b1'], self.params['b2'], self.params['b3']

        grads = {}
        batch_num = x.shape[0]

        # forward
        a1 = np.dot(x, W1) + b1
        z1 = self._activate(a1)

        a2 = np.dot(z1, W2) + b2
        z2 = self._activate(a2)

        a3 = np.dot(z2, W3) + b3
        y = softmax(a3)

        # backward
        dy = (y - t) / batch_num

        grads['W3'] = np.dot(z2.T, dy)
        grads['b3'] = np.sum(dy, axis=0)

        dz2 = np.dot(dy, W3.T)
        da2 = self._activate_grad(a2) * dz2

        grads['W2'] = np.dot(z1.T, da2)
        grads['b2'] = np.sum(da2, axis=0)

        dz1 = np.dot(da2, W2.T)
        da1 = self._activate_grad(a1) * dz1

        grads['W1'] = np.dot(x.T, da1)
        grads['b1'] = np.sum(da1, axis=0)

        return grads


def train_network(network, x_train, t_train, x_test, t_test,
                  epochs=30, batch_size=200, learning_rate=0.05):
    train_size = x_train.shape[0]
    iter_per_epoch = train_size // batch_size

    train_loss_list = []
    train_acc_list = []
    test_acc_list = []

    for epoch in range(epochs):
        for i in range(iter_per_epoch):
            batch_mask = np.random.choice(train_size, batch_size)
            x_batch = x_train[batch_mask]
            t_batch = t_train[batch_mask]

            grad = network.gradient(x_batch, t_batch)

            for key in network.params.keys():
                network.params[key] -= learning_rate * grad[key]

        train_loss = network.loss(x_train[:1000], t_train[:1000])
        train_acc = network.accuracy(x_train[:1000], t_train[:1000])
        test_acc = network.accuracy(x_test, t_test)

        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)

        print(f"Epoch {epoch+1:2d} | loss = {train_loss:.4f} | "
              f"train acc = {train_acc:.4f} | test acc = {test_acc:.4f}")

    return train_loss_list, train_acc_list, test_acc_list


# MNIST 데이터 로드
(x_train, t_train), (x_test, t_test) = load_mnist(
    normalize=True,
    one_hot_label=True
)

# 실험 설정
epochs = 30
batch_size = 200
learning_rate = 0.05

results = {}

# 1. 2층 sigmoid
print("\n==== 2-Layer Sigmoid ====")
net_2_sigmoid = TwoLayerNet(784, 50, 10, activation='sigmoid')
results['2-layer sigmoid'] = train_network(
    net_2_sigmoid, x_train, t_train, x_test, t_test,
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
)

# 2. 2층 relu
print("\n==== 2-Layer ReLU ====")
net_2_relu = TwoLayerNet(784, 50, 10, activation='relu')
results['2-layer relu'] = train_network(
    net_2_relu, x_train, t_train, x_test, t_test,
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
)

# 3. 3층 sigmoid
# sigmoid 미분값이 계속 곱해지지만 앞쪽으로 갈수록 gradient가 0이 된다.
# 학습이 느림
# 미분값 최대 0.25
print("\n==== 3-Layer Sigmoid ====")
net_3_sigmoid = ThreeLayerNet(784, 100, 50, 10, activation='sigmoid')
results['3-layer sigmoid'] = train_network(
    net_3_sigmoid, x_train, t_train, x_test, t_test,
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
)

# 4. 3층 relu
# 미분값이 최대 1
print("\n==== 3-Layer ReLU ====")
net_3_relu = ThreeLayerNet(784, 100, 50, 10, activation='relu')
results['3-layer relu'] = train_network(
    net_3_relu, x_train, t_train, x_test, t_test,
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
)


# 그래프
x = np.arange(1, epochs + 1)

plt.figure(figsize=(12, 5))
for key in results:
    train_loss_list, train_acc_list, test_acc_list = results[key]
    plt.plot(x, train_loss_list, label=key)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Epoch vs Loss')
plt.legend()
plt.grid()

plt.figure(figsize=(12, 5))
for key in results:
    train_loss_list, train_acc_list, test_acc_list = results[key]
    plt.plot(x, test_acc_list, label=key)
plt.xlabel('Epoch')
plt.ylabel('Test Accuracy')
plt.title('Epoch vs Test Accuracy')
plt.legend()
plt.grid()

plt.show()