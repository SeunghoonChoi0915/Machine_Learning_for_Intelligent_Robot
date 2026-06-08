import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


# 1. 하이퍼파라미터
batch_size = 128
latent_dim = 32
epochs = 7 # 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 2. 데이터셋 MNIST
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    transform=transform,
    download=True
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    transform=transform,
    download=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)


# 3. AutoEncoder 정의
class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid(),
            nn.Unflatten(1, (1, 28, 28))
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


# 4. 학습 준비
model = AutoEncoder().to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)


# 5. 학습 루프
for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for xb, _ in train_loader:

        xb = xb.to(device)

        output = model(xb)

        loss = criterion(output, xb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {running_loss / len(train_loader):.4f}"
    )


# 6. Test dataset으로 입력 이미지와 복원 이미지 확인
model.eval()

with torch.no_grad():

    images, _ = next(iter(test_loader))

    images = images.to(device)

    recon = model(images)


# 7. 입력 이미지 / 출력 이미지 시각화
n = 8

plt.figure(figsize=(16, 4))

for i in range(n):

    # 입력 이미지
    plt.subplot(2, n, i + 1)
    plt.imshow(images[i].cpu().squeeze(), cmap='gray')
    plt.title("Input")
    plt.axis('off')

    # 출력 이미지
    plt.subplot(2, n, n + i + 1)
    plt.imshow(recon[i].cpu().squeeze(), cmap='gray')
    plt.title("Output")
    plt.axis('off')

plt.suptitle("Input Image vs Reconstructed Output Image")
plt.show()


# 8. Random latent vector를 Decoder에 넣어 이미지 생성
with torch.no_grad():

    n = 8

    latent_vectors = torch.randn(n, latent_dim).to(device)

    generated = model.decoder(latent_vectors)


plt.figure(figsize=(16, 2))

for i in range(n):

    plt.subplot(1, n, i + 1)

    plt.imshow(generated[i].cpu().squeeze(), cmap='gray')

    plt.axis('off')

plt.suptitle("Images from Random Latent Vectors")
plt.show()


# 9. Latent space의 z 값 변화
# test image 하나를 가져와서 encoder를 통과시킨 뒤 z를 얻음
images, _ = next(iter(test_loader))

x = images[0].unsqueeze(0).to(device)

with torch.no_grad():

    z = model.encoder(x)


# z의 몇 번째 차원을 바꿀지 선택
dim_to_modify = 2

# 바꿀 z 값 범위
mod_range = torch.linspace(-3, 3, steps=9).to(device)

# 원래 z를 9개 복사
modified_latents = z.repeat(len(mod_range), 1)

# z의 특정 차원 값만 -3부터 3까지 변경
modified_latents[:, dim_to_modify] = mod_range

# 변경된 z를 decoder에 넣어서 이미지 복원
with torch.no_grad():

    decoded_imgs = model.decoder(modified_latents)


# 10. z 값 변화에 따른 이미지 출력
plt.figure(figsize=(18, 2))

for i in range(len(mod_range)):

    plt.subplot(1, len(mod_range), i + 1)

    plt.imshow(
        decoded_imgs[i].cpu().squeeze(),
        cmap='gray'
    )

    plt.title(f"z={mod_range[i]:.1f}")

    plt.axis('off')

plt.suptitle(f"Latent Space z[{dim_to_modify}] Variation")
plt.show()