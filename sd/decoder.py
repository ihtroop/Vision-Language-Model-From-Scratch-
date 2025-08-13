import torch 
from torch import nn
import torch.nn.functional as F
from attention import SelfAttention


class VAE_AttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.groupnorm = nn.GroupNorm(32, channels)
        self.attention = SelfAttention(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, channels/features, height, width)
        residue = x 
        n ,c ,h , w = x.shape
        x = x .view(n, c, h * w)
        x = x.transpose(-1 , -2) # # (batch_size, height * width, channels/features) each pixel with its own embedding trys to relate to each other
        
        x = self.attention(x) # (batch_size, height * width, channels/features)
        x = x.transpose(-1, -2)

        x = x.view(n, c, h, w)  # (batch_size, channels/features, height, width)

        x += residue 

        return x 



class VAE_ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super.groupnorm_1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.groupnorm_2 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels == out_channels:
            self.residual_layer = nn.Identity()  # Identity layer if input and output channels are the same
        else :
            self.residual_layer = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        # x:(bactch_size, in_channels, height, width)
        residual = x
        x = self.groupnorm_1(x)
        x = F.silu(x)
        x = self.conv1(x)
        x = self.groupnorm_2(x)
        x = F.silu(x)
        x = self.conv2(x)
        return x + self.residual_layer(residual)  # Add the residual connection
    

    class VAE_decoder(nn.Sequential):
        def __init__(self):
            super().__init__(
                # Initial processing
                nn.Conv2d(8, 512, kernel_size=3, padding=0),  # input channels = 8 , output channels = 512

                nn.Conv2d(4,512 , Kernel_size=1, padding=1),  # output channels = 512

                VAE_ResidualBlock(512 , 512),
                VAE_AttentionBlock(512),
                VAE_ResidualBlock(512 , 512),
                VAE_ResidualBlock(512 , 512),
                VAE_ResidualBlock(512 , 512),
               #(Batch_size , 512, height/8, width/8) -> (Batch_size, 512, height/8, width/8)
                VAE_ResidualBlock(512, 512),
                #(batch_size, 512, height/8, width/8) -> (batch_size, 512, height/4, width/4)
                nn.Upsample(scale_factor=2), 

                nn.Conv2d(512, 256, kernel_size=3, padding=1),  

                VAE_ResidualBlock(512 , 512),
                VAE_ResidualBlock(512 , 512),
                VAE_ResidualBlock(512 , 512),
                
                nn.Upsample(scale_factor=2),  

                nn.Conv2d(512, 512, kernel_size=3, padding=1),  # output channels = 256

                VAE_ResidualBlock(512 , 256), 
                VAE_ResidualBlock(256 , 256),
                VAE_ResidualBlock(256 , 256),

                nn.Upsample(scale_factor=2),  # (batch_size, 256, height/4, width/4) -> (batch_size, 256, height/2, width/2)

                nn.Conv2d(256, 128, kernel_size=3, padding=1),  # output channels = 128

                VAE_ResidualBlock(256 , 128),
                VAE_ResidualBlock(128 , 128),
                VAE_ResidualBlock(128 , 128),

                nn.GroupNorm(32, 128),  # Group normalization with 32 groups
                nn.SiLU(),  # Activation function - SiLU (Sigmoid Linear Unit)

                #(batch_size, 128, height/2, width/2) -> (batch_size, 3 , height, width)
                nn.Conv2d(128, 8, kernel_size=3, padding=1),  # output channels = 8




            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the decoder.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, ,4  height/8, width/8).
        
        Returns:
            torch.Tensor: Decoded tensor of shape (batch_size, 3, height, width).
        """
        x /= 0.18215 
        for module in self :
            x = module(x)
        # x: (batch_size, 3, height, width)
        return x 