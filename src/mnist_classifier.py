import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)


class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(1, 8, 3) #1canal, 8filtres, et du 3x3
        self.pool = nn.MaxPool2d(2)# réduis img

        self.fc1 = nn.Linear(8 * 13 * 13, 10)

    def forward(self, x):

        x = self.conv(x)
        x = torch.relu(x)

        x = self.pool(x)

        x = x.view(x.size(0), -1) # 2D -> 1D

        x = self.fc1(x)

        return x


model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 3

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} - Loss : {total_loss:.4f}")

#les tests
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predicted = outputs.argmax(1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"\nAccuracy : {accuracy:.2f}%")

torch.save(model.state_dict(), "outputs/mnist_model.pth")

print("Modèle saved")