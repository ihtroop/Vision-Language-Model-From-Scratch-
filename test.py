import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T

# Function to display one feature channel as an image
def show_feature(tensor, title):
    # Convert to numpy for visualization
    img = tensor.detach().cpu().numpy()
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')

# Load a sample image and prepare it (resize and normalize)
image_path = 'pexels-kerber-774731.jpg'  # Replace with your image path
image = Image.open(image_path).convert('RGB')
image = image.resize((64, 64))  # resize for demo
transform = T.ToTensor()
img_tensor = transform(image).unsqueeze(0)  # Shape: (1, 3, 64, 64)

# First convolution layer: RGB 3 channels to 64 feature maps
conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
features = conv1(img_tensor)

print("Input image tensor shape:", img_tensor.shape)
print("After first conv layer:", features.shape)

# Define a Residual Block
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x  # Save the original input to add later
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual  # Add the input to the processed output (residual connection)
        out = self.relu(out)
        return out

# Instantiate residual block with 64 channels
res_block = ResidualBlock(64)

# Pass features through Residual block
features_after_resblock = res_block(features)

print("After residual block:", features_after_resblock.shape)

# Pass features through a plain convolution block (for comparison)
conv_block = nn.Sequential(
    nn.Conv2d(64, 64, kernel_size=3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Conv2d(64, 64, kernel_size=3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
)
features_after_convblock = conv_block(features)

print("After plain conv block:", features_after_convblock.shape)

# Visualize the first feature channel at each stage
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
show_feature(features[0,0], 'After Conv1 (Feature 0)')

plt.subplot(1,3,2)
show_feature(features_after_resblock[0,0], 'After Residual Block (Feature 0)')

plt.subplot(1,3,3)
show_feature(features_after_convblock[0,0], 'After Plain Conv Block (Feature 0)')

plt.show()
