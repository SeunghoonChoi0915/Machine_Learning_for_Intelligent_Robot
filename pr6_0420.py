# coding: utf-8
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from common.functions import softmax, cross_entropy_error


# 활성화 함수들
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



class ThreeLayerNet:
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, activation='relu'):
        self.params = {}
        self.activation = activation

        self.params['W1'] = 0.01 * np.random.randn(input_size, hidden_size1)
        self.params['b1'] = np.zeros(hidden_size1)

        self.params['W2'] = 0.01 * np.random.randn(hidden_size1, hidden_size2)
        self.params['b2'] = np.zeros(hidden_size2)

        self.params['W3'] = 0.01 * np.random.randn(hidden_size2, output_size)
        self.params['b3'] = np.zeros(output_size)

    def _activate(self, x):
        return relu(x) if self.activation == 'relu' else sigmoid(x)

    def _activate_grad(self, x):
        return relu_grad(x) if self.activation == 'relu' else sigmoid_grad(x)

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

        if t.ndim != 1:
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


# optimzer들
class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params, grads):
        for key in params:
            params[key] -= self.lr * grads[key]


class Momentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = {}

    def update(self, params, grads):
        for key in params:
            if key not in self.v:
                self.v[key] = np.zeros_like(params[key])

            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            params[key] += self.v[key]


class AdaGrad:
    def __init__(self, lr=0.01):
        self.lr = lr
        self.h = {}
        self.eps = 1e-7

    def update(self, params, grads):
        for key in params:
            if key not in self.h:
                self.h[key] = np.zeros_like(params[key])

            self.h[key] += grads[key] ** 2
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + self.eps)


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.m = {}
        self.v = {}
        self.t = 0
        self.eps = 1e-7

    def update(self, params, grads):
        self.t += 1

        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])

            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grads[key] ** 2)

            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)



def train_network(network, optimizer, x_train, t_train, x_test, t_test,
                  max_iter=2000, batch_size=100):

    train_size = x_train.shape[0]
    iter_per_epoch = train_size // batch_size

    train_loss_list = []
    train_acc_list = []
    test_acc_list = []

    for i in range(max_iter):

        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = x_train[batch_mask]
        t_batch = t_train[batch_mask]

        grads = network.gradient(x_batch, t_batch)
        optimizer.update(network.params, grads)

        loss = network.loss(x_batch, t_batch)
        train_loss_list.append(loss)

        if i % iter_per_epoch == 0:
            train_acc = network.accuracy(x_train[:1000], t_train[:1000])
            test_acc = network.accuracy(x_test, t_test)

            train_acc_list.append(train_acc)
            test_acc_list.append(test_acc)

            print(f"iter {i:4d} | loss={loss:.4f} | train_acc={train_acc:.4f} | test_acc={test_acc:.4f}")

    return train_loss_list, train_acc_list, test_acc_list

# 데이터 로딩
(x_train, t_train), (x_test, t_test) = load_mnist(
    normalize=True,
    one_hot_label=True
)


optimizers = {
    'SGD': SGD(lr=0.05),
    'Momentum': Momentum(lr=0.01, momentum=0.9),
    'AdaGrad': AdaGrad(lr=0.01),
    'Adam': Adam(lr=0.01)
}

results = {}

for key in optimizers:
    print(f"\n===== Optimizer: {key} =====")

    network = ThreeLayerNet(784, 100, 50, 10)

    results[key] = train_network(
        network,
        optimizers[key],
        x_train, t_train, x_test, t_test,
        max_iter=2000,
        batch_size=100
    )


# Loss Graph
plt.figure(figsize=(12,5))
for key in results:
    loss_list, _, _ = results[key]
    plt.plot(loss_list, label=key)

plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Optimizer Comparison - Loss")
plt.legend()
plt.grid()


# Accuracy Graph
plt.figure(figsize=(12,5))
for key in results:
    _, _, test_acc_list = results[key]
    plt.plot(test_acc_list, label=key)

plt.xlabel("Epoch")
plt.ylabel("Test Accuracy")
plt.title("Optimizer Comparison - Accuracy")
plt.legend()
plt.grid()

plt.show()