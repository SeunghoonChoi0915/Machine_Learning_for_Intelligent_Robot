import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

def relu(x): 
    return np.maximum(0, x)

def using_sigmoid(x1, x2):
    x = np.array([x1, x2])
    w1 = np.array([[0.1, 0.3, 0.5],
                  [0.2, 0.4, 0.6]])
    w2 = np.array([[0.1, 0.3],
                  [0.2, 0.4],
                  [0.3, 0.5]])
    w3 = np.array([[0.1, 0.2],
                  [0.3, 0.4]])
    b1 = np.array([0.3, 0.2, 0.1])
    b2 = np.array([0.1, 0.2])
    b3 = np.array([0.5, 0.1])
    
    A1 = np.dot(x, w1) + b1 
    z1 = sigmoid(A1)
    A2 = np.dot(z1, w2) + b2
    z2 = sigmoid(A2)
    A3 = np.dot(z2, w3) + b3
    z3 = sigmoid(A3)
    
    return z3 

def using_relu(x1, x2):
    x = np.array([x1, x2])
    w1 = np.array([[0.1, 0.3, 0.6],
                  [0.2, 0.4, 0.6]])
    w2 = np.array([[0.1, 0.3],
                  [0.2, 0.4],
                  [0.3, 0.5]])
    w3 = np.array([[0.1, 0.2],
                  [0.3, 0.4]])
    b1 = np.array([0.3, 0.2, 0.1])
    b2 = np.array([0.1, 0.2])
    b3 = np.array([0.5, 0.1])
    
    A1 = np.dot(x, w1) + b1 
    z1 = relu(A1)
    A2 = np.dot(z1, w2) + b2
    z2 = relu(A2)
    A3 = np.dot(z2, w3) + b3
    z3 = relu(A3)
    
    return z3 
    
    
result = using_sigmoid(1.2, 1.0)
print(f"시그모이드를 활용한 결과: {result}")

result_relu = using_relu(1.2, 1.0)
print(f"relu를 활용한 결과: {result_relu}")