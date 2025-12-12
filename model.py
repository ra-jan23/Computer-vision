
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Convolutional layers
        # Input: 3 x 32 x 32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1) # -> 32 x 32 x 32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # -> 64 x 32 x 32
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # -> 128 x 32 x 32
        
        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        # After 3 max pools (one after each conv block logic, but here let's apply pool after each or fewer)
        # Let's do: Conv1 -> Relu -> Pool -> Conv2 -> Relu -> Pool -> Conv3 -> Relu -> Pool
        # Input: 32x32. Pool1 -> 16x16. Pool2 -> 8x8. Pool3 -> 4x4.
        # Final feature map size: 128 channels * 4 * 4
        
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 10) # 10 classes for CIFAR-10
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Conv 1
        x = self.pool(F.relu(self.conv1(x)))
        # Conv 2
        x = self.pool(F.relu(self.conv2(x)))
        # Conv 3
        x = self.pool(F.relu(self.conv3(x)))
        
        # Flatten
        x = x.view(-1, 128 * 4 * 4)
        
        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    # Test the model with valid input
    model = SimpleCNN()
    print(model)
    input_tensor = torch.randn(1, 3, 32, 32)
    output = model(input_tensor)
    print(f"\nInput shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")
