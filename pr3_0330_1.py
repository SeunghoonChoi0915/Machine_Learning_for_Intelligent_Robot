import numpy as np


def function_2(x):
    return np.sum(x**2)

def _numerical_gradient_no_batch(f, x):
    h = 1e-4
    grad = np.zeros_like(x)

    for idx in range(x.size):
        tmp_val = x[idx]

        x[idx] = tmp_val + h
        fxh1 = f(x)

        x[idx] = tmp_val - h
        fxh2 = f(x)

        grad[idx] = (fxh1 - fxh2) / (2*h)
        x[idx] = tmp_val

    return grad

def gradient_descent(f, init_x, lr=0.1, step_num=1000):
    x = init_x

    for i in range(step_num):
        grad = _numerical_gradient_no_batch(f, x)
        x = x - lr * grad

    return x

init_x = np.array([-3.0, 4.0])

result = gradient_descent(function_2, init_x)

print("최솟값 위치:", result)