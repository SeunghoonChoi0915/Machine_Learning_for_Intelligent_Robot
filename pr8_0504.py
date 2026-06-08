import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) 
])

batch_size = 30 # 1 eppch 2000

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# CNN 모델 
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # 1 * 28 * 28
        # (28 + 2 * 1 - 3) / 1 + 1 = 28 
        # 28 * 28 
        # Convolutional Layer 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        # 32 * 28 * 28 -> 32 * 14 * 14
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Convolutional Layer 2
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        # pooling 후 64 * 7 * 7
        # Convolutional Layer 3 
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        # pooling 후 128 * 3 * 3
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(3 * 3 * 128, 128) # 1152 -> 128
        self.fc2 = nn.Linear(128, 10) # 128 -> 10

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        x = x.view(-1, 3 * 3 * 128) # Flatten 

        x = F.relu(self.fc1(x))
        x = self.fc2(x) # Output layer
        return x

# Model / Optimizer / Loss
model = CNN().to(device) 

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Training 루프
epochs = 5

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {100. * correct / total:.2f}%")


# Test Accuracy
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)

        _, predicted = torch.max(outputs, 1)

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

print(f"Test Accuracy: {100. * correct / total:.2f}%")