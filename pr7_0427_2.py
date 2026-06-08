# coding: utf-8

"""
cuda 확인용
"""
# import torch


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(device)
# N, D = 3, 4


# x = torch.rand((N, D), requires_grad=True, device=device)
# y = torch.rand((N, D), requires_grad=True, device=device)
# z = torch.rand((N, D), requires_grad=True, device=device)

# # 연산
# a = x * y
# b = a + z
# c = torch.sum(b)

# # backward
# c.backward()

# # 출력
# print(c.grad_fn)
# print(x.data)
# print(x.grad)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ThreeLayerNet(nn.Module):
    def __init__(self):
        super(ThreeLayerNet, self).__init__()

        # Linear layers
        self.fc1 = nn.Linear(784, 100)
        self.bn1 = nn.BatchNorm1d(100)

        self.fc2 = nn.Linear(100, 50)
        self.bn2 = nn.BatchNorm1d(50)

        self.fc3 = nn.Linear(50, 10)

    def forward(self, x):
        x = x.view(-1, 784)

        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)

        return x

batch_size = 100

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST(
        './data',
        train=True,
        download=True,
        transform=transforms.ToTensor()
    ),
    batch_size=batch_size,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST(
        './data',
        train=False,
        transform=transforms.ToTensor()
    ),
    batch_size=batch_size,
    shuffle=False
)



# Model / Optimizer / Loss

model = ThreeLayerNet().to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Training 
epochs = 5

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for data, target in train_loader:
        data = data.to(device)
        target = target.to(device)

        optimizer.zero_grad()

        output = model(data)
        loss = criterion(output, target)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")


# Test Accuracy
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for data, target in test_loader:
        data = data.to(device)
        target = target.to(device)

        output = model(data)
        pred = output.argmax(dim=1)

        correct += pred.eq(target).sum().item()
        total += target.size(0)

print(f"Test Accuracy: {100. * correct / total:.2f}%")