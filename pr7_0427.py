# coding: utf-8
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from common.functions import softmax, cross_entropy_error


def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    grad = np.zeros_like(x)
    grad[x > 0] = 1
    return grad


class ThreeLayerNet:
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        self.params = {}

        # He 초기값 사용
        self.params['W1'] = np.random.randn(input_size, hidden_size1) * np.sqrt(2.0 / input_size)
        self.params['b1'] = np.zeros((1, hidden_size1))

        self.params['W2'] = np.random.randn(hidden_size1, hidden_size2) * np.sqrt(2.0 / hidden_size1)
        self.params['b2'] = np.zeros((1, hidden_size2))

        self.params['W3'] = np.random.randn(hidden_size2, output_size) * np.sqrt(2.0 / hidden_size2)
        self.params['b3'] = np.zeros((1, output_size))

    
        self.params['gamma1'] = np.ones((1, hidden_size1))
        self.params['beta1'] = np.zeros((1, hidden_size1))

        self.params['gamma2'] = np.ones((1, hidden_size2))
        self.params['beta2'] = np.zeros((1, hidden_size2))

        self.running_mean1 = np.zeros((1, hidden_size1))
        self.running_var1 = np.zeros((1, hidden_size1))

        self.running_mean2 = np.zeros((1, hidden_size2))
        self.running_var2 = np.zeros((1, hidden_size2))

        self.momentum = 0.9
        self.epsilon = 1e-7


    def predict(self, x, train=True):
        W1, W2, W3 = self.params['W1'], self.params['W2'], self.params['W3']
        b1, b2, b3 = self.params['b1'], self.params['b2'], self.params['b3']
        gamma1, beta1 = self.params['gamma1'], self.params['beta1']
        gamma2, beta2 = self.params['gamma2'], self.params['beta2']

        z1 = np.dot(x, W1) + b1

     
        if train:
            batch_mean1 = np.mean(z1, axis=0, keepdims=True)
            batch_var1 = np.var(z1, axis=0, keepdims=True)
            z1_norm = (z1 - batch_mean1) / np.sqrt(batch_var1 + self.epsilon)

            self.running_mean1 = self.momentum * self.running_mean1 + (1 - self.momentum) * batch_mean1
            self.running_var1 = self.momentum * self.running_var1 + (1 - self.momentum) * batch_var1
        else:
            z1_norm = (z1 - self.running_mean1) / np.sqrt(self.running_var1 + self.epsilon)

        bn_output1 = gamma1 * z1_norm + beta1

        # ReLU
        a1 = relu(bn_output1)

        
        # 2층 Affine
        z2 = np.dot(a1, W2) + b2

        if train:
            batch_mean2 = np.mean(z2, axis=0, keepdims=True)
            batch_var2 = np.var(z2, axis=0, keepdims=True)
            z2_norm = (z2 - batch_mean2) / np.sqrt(batch_var2 + self.epsilon)

            self.running_mean2 = self.momentum * self.running_mean2 + (1 - self.momentum) * batch_mean2
            self.running_var2 = self.momentum * self.running_var2 + (1 - self.momentum) * batch_var2
        else:
            z2_norm = (z2 - self.running_mean2) / np.sqrt(self.running_var2 + self.epsilon)

        bn_output2 = gamma2 * z2_norm + beta2

        # ReLU
        a2 = relu(bn_output2)

        
        # 3층 Affine + Softmax
        z3 = np.dot(a2, W3) + b3
        y = softmax(z3)

        return y


    def loss(self, x, t):
        y = self.predict(x, train=True)
        return cross_entropy_error(y, t)


    def accuracy(self, x, t):
        y = self.predict(x, train=False)
        y = np.argmax(y, axis=1)

        if t.ndim != 1:
            t = np.argmax(t, axis=1)

        return np.sum(y == t) / float(x.shape[0])


    def gradient(self, x, t):
        W1, W2, W3 = self.params['W1'], self.params['W2'], self.params['W3']
        b1, b2, b3 = self.params['b1'], self.params['b2'], self.params['b3']
        gamma1, beta1 = self.params['gamma1'], self.params['beta1']
        gamma2, beta2 = self.params['gamma2'], self.params['beta2']

        grads = {}
        batch_size = x.shape[0]

        # 1층
        z1 = np.dot(x, W1) + b1

        batch_mean1 = np.mean(z1, axis=0, keepdims=True)
        batch_var1 = np.var(z1, axis=0, keepdims=True)
        z1_norm = (z1 - batch_mean1) / np.sqrt(batch_var1 + self.epsilon)
        bn_output1 = gamma1 * z1_norm + beta1
        a1 = relu(bn_output1)

        self.running_mean1 = self.momentum * self.running_mean1 + (1 - self.momentum) * batch_mean1
        self.running_var1 = self.momentum * self.running_var1 + (1 - self.momentum) * batch_var1

        # 2층
        z2 = np.dot(a1, W2) + b2

        batch_mean2 = np.mean(z2, axis=0, keepdims=True)
        batch_var2 = np.var(z2, axis=0, keepdims=True)
        z2_norm = (z2 - batch_mean2) / np.sqrt(batch_var2 + self.epsilon)
        bn_output2 = gamma2 * z2_norm + beta2
        a2 = relu(bn_output2)

        self.running_mean2 = self.momentum * self.running_mean2 + (1 - self.momentum) * batch_mean2
        self.running_var2 = self.momentum * self.running_var2 + (1 - self.momentum) * batch_var2

        # 3층
        z3 = np.dot(a2, W3) + b3
        y = softmax(z3)

        # Backpropagation

        dy = (y - t) / batch_size

        # output layer
        grads['W3'] = a2.T @ dy
        grads['b3'] = np.sum(dy, axis=0, keepdims=True)

      
        # BatchNorm 2 backward

        da2 = dy @ W3.T
        dbn2 = da2 * relu_grad(bn_output2)

        grads['gamma2'] = np.sum(dbn2 * z2_norm, axis=0, keepdims=True)
        grads['beta2'] = np.sum(dbn2, axis=0, keepdims=True)

        dz2_norm = dbn2 * gamma2

        dbatch_var2 = np.sum(
            dz2_norm * (z2 - batch_mean2) * -0.5 * (batch_var2 + self.epsilon) ** (-1.5),
            axis=0,
            keepdims=True
        )

        dbatch_mean2 = (
            np.sum(dz2_norm * -1 / np.sqrt(batch_var2 + self.epsilon), axis=0, keepdims=True)
            + dbatch_var2 * np.mean(-2 * (z2 - batch_mean2), axis=0, keepdims=True)
        )

        dz2 = (
            dz2_norm / np.sqrt(batch_var2 + self.epsilon)
            + dbatch_var2 * 2 * (z2 - batch_mean2) / batch_size
            + dbatch_mean2 / batch_size
        )

        grads['W2'] = a1.T @ dz2
        grads['b2'] = np.sum(dz2, axis=0, keepdims=True)

       
        # BatchNorm 1 backward
        da1 = dz2 @ W2.T
        dbn1 = da1 * relu_grad(bn_output1)

        grads['gamma1'] = np.sum(dbn1 * z1_norm, axis=0, keepdims=True)
        grads['beta1'] = np.sum(dbn1, axis=0, keepdims=True)

        dz1_norm = dbn1 * gamma1

        dbatch_var1 = np.sum(
            dz1_norm * (z1 - batch_mean1) * -0.5 * (batch_var1 + self.epsilon) ** (-1.5),
            axis=0,
            keepdims=True
        )

        dbatch_mean1 = (
            np.sum(dz1_norm * -1 / np.sqrt(batch_var1 + self.epsilon), axis=0, keepdims=True)
            + dbatch_var1 * np.mean(-2 * (z1 - batch_mean1), axis=0, keepdims=True)
        )

        dz1 = (
            dz1_norm / np.sqrt(batch_var1 + self.epsilon)
            + dbatch_var1 * 2 * (z1 - batch_mean1) / batch_size
            + dbatch_mean1 / batch_size
        )

        grads['W1'] = x.T @ dz1
        grads['b1'] = np.sum(dz1, axis=0, keepdims=True)

        return grads



# Optimizers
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


(x_train, t_train), (x_test, t_test) = load_mnist(
    normalize=True,
    one_hot_label=True
)

optimizers = {
    'Adam': Adam(lr=0.001)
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


plt.figure(figsize=(12, 5))
for key in results:
    loss_list, _, _ = results[key]
    plt.plot(loss_list, label=key)

plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("3 Layer Network + Batch Normalization - Loss")
plt.legend()
plt.grid()


# plt.figure(figsize=(12, 5))
# for key in results:
#     _, _, test_acc_list = results[key]
#     plt.plot(test_acc_list, label=key)

# plt.xlabel("Epoch")
# plt.ylabel("Test Accuracy")
# plt.title("3 Layer Network + Batch Normalization - Accuracy")
# plt.legend()
# plt.grid()

plt.show()