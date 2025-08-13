import torch 
from torch import nn
import torch.nn.functional as F  # Fixed import
from decoder import VAE_AttentionBlock, VAE_ResidualBlock

class VAE_Encoder(nn.Sequential):  
    def __init__(self):
        super().__init__(
        
        # Sequence of layers that reduces spatial dimensions but increases feature channels
            #                                 the applied convolution outputs the following
            # Input: (batch_size, 3, 512, 512) -> Output: (batch_size, 128, 512, 512)
            # initially the image has 3 channels (RGB) and outputs 128 features for the
            #  same image The layer will output 128 feature maps (channels) after the convolution operation. These can be interpreted as 128 different ways of filtering or extracting features from the input
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            
            # Residual blocks maintain spatial dimensions
            #A VAE_ResidualBlock(128, 128) is a building block commonly used in modern variational autoencoder (VAE) architectures. 
            # It combines the principles of residual learning (as in ResNet) with layers tailored for VAEs. 
            # Its primary function is to improve feature extraction and training stability by allowing the model to learn
            #  modifications (the "residuals") to the input features, while also providing a shortcut (skip connection) for information flow.

            # (batch_size, 128, 512, 512) -> (batch_size, 128, 512, 512)
            VAE_ResidualBlock(128, 128),
            VAE_ResidualBlock(128, 128),
            
            # Downsample: reduce spatial dimensions by half
            # (batch_size, 128, 512, 512) -> (batch_size, 128, 256, 256) input channels = 128 , output channels = 128
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
            
            # More residual blocks
            VAE_ResidualBlock(128, 256),#outputs 256 features 
            VAE_ResidualBlock(256, 256),
            
            # Further downsampling
            # (batch_size, 256, height / 2, width / 2) -> (batch_size, 256, height / 4, width / 4)
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=0),
            
            # More processing , residual - conv and normalization
            VAE_ResidualBlock(256, 512),
            VAE_ResidualBlock(512, 512),
            
            # Continue downsampling
            # (batch_size, 512, 128, 128) -> (batch_size, 512, 64, 64)
            nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=0),
            
            VAE_ResidualBlock(512, 512),
            VAE_ResidualBlock(512, 512),
            VAE_ResidualBlock(512, 512),
          #each pixel relates to each other we dont reduce size as it is a sequence to sequence model 
            VAE_AttentionBlock(512 ),
            
            VAE_ResidualBlock(512, 512),

            nn.GroupNorm(32 , 512),#no of groups = 32 , no of features = 512
            nn.SiLU(),#activation fuction  - signal linear unit works better than relu no particular reason for using it here 
            nn.Conv2d(512 ,8, kernel_size=3 , padding=1), #output channels = 512
            nn.Conv2d(8, 8, kernel_size=1, padding=0), #output channels = 8
          #this turns the image to compressed latent space of 8 channels
          #it is an autoencoder not a variational autoencoder  , beacause we are not using a latent space , the latent space represents the parameters of a multivariate normal distribution
           
        )
    def forward(self, x:torch.Tensor, noise : torch.Tensor) -> torch.Tensor:
        """
        noise has the same shape as x and is used to add noise to the input tensor.
        Forward pass through the encoder.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).
            noise() -> ((batch_size, out_channels, height/8, width/8))-> same size as output 
        
        Returns:
            torch.Tensor: Encoded tensor.
        """
        for module in self:
             if getattr(module , 'stride',None) == (2, 2):
                x = F.pad(x, (0, 1, 0, 1)) #add layer of pixel to right and bottom side of image 
             x = module(x)
            
        #batch_size , 8 , height, width -> two tensors of shape (batch_size, 4, height/8, width/8)
        mean , log_variance = torch.chunk(x, 2, dim=1)  # Split the tensor into mean and log variance
        log_variance = torch.clamp(log_variance, -30.0, 20.0)  # Clamp log variance to avoid numerical issues

        variance = log_variance.exp()
        std = variance.sqrt()
        #Z= N(0 ,1 ) -> N(mean , variance)=X?
        #X= mean + stdev * Z
        x = mean +std * noise  # Reparameterization trick

        #scale the output by a constant 
        x *= 0.18215

        return x

