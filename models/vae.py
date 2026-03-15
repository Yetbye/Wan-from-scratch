import torch
import torch.nn as nn
import torch.nn.functional as F

class VideoVAE(nn.Module):
    """
    简化的视频VAE（变分自编码器）
    用于视频的编码和解码，使用3D卷积网络处理时间维度
    """
    
    def __init__(self, in_channels=3, latent_dim=256, hidden_dims=None):
        """
        初始化VideoVAE
        
        Args:
            in_channels: 输入视频的通道数，默认为3（RGB）
            latent_dim: 潜在空间的维度
            hidden_dims: 编码器和解码器的隐藏维度列表
        """
        super(VideoVAE, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [32, 64, 128, 256]
        
        self.latent_dim = latent_dim
        
        # 编码器
        encoder_modules = []
        current_channels = in_channels
        
        # 3D卷积编码器
        for h_dim in hidden_dims:
            encoder_modules.append(
                nn.Sequential(
                    nn.Conv3d(current_channels, h_dim, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm3d(h_dim),
                    nn.ReLU()
                )
            )
            current_channels = h_dim
        
        self.encoder = nn.Sequential(*encoder_modules)
        
        # 潜在空间映射
        self.fc_mu = nn.Linear(current_channels * 2 * 2 * 2, latent_dim)  # 假设输入视频大小为64x64x16
        self.fc_var = nn.Linear(current_channels * 2 * 2 * 2, latent_dim)
        
        # 解码器
        self.decoder_input = nn.Linear(latent_dim, current_channels * 2 * 2 * 2)
        
        decoder_modules = []
        hidden_dims.reverse()
        
        for i in range(len(hidden_dims) - 1):
            decoder_modules.append(
                nn.Sequential(
                    nn.ConvTranspose3d(hidden_dims[i], hidden_dims[i+1], 
                                      kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.BatchNorm3d(hidden_dims[i+1]),
                    nn.ReLU()
                )
            )
        
        # 最后一层输出
        decoder_modules.append(
            nn.Sequential(
                nn.ConvTranspose3d(hidden_dims[-1], in_channels, 
                                  kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.Sigmoid()  # 输出范围[0, 1]
            )
        )
        
        self.decoder = nn.Sequential(*decoder_modules)
    
    def encode(self, x):
        """
        编码视频到潜在空间
        
        Args:
            x: 输入视频，形状为 [batch_size, channels, time, height, width]
            
        Returns:
            mu: 潜在空间的均值
            log_var: 潜在空间的对数方差
        """
        result = self.encoder(x)
        result = torch.flatten(result, start_dim=1)
        
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        
        return mu, log_var
    
    def reparameterize(self, mu, log_var):
        """
        重参数化技巧，从潜在分布中采样
        
        Args:
            mu: 潜在空间的均值
            log_var: 潜在空间的对数方差
            
        Returns:
            采样的潜在向量
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """
        从潜在空间解码到视频
        
        Args:
            z: 潜在向量
            
        Returns:
            解码的视频
        """
        result = self.decoder_input(z)
        result = result.view(-1, 256, 2, 2, 2)  # 重塑为 [batch_size, 256, 2, 2, 2]
        result = self.decoder(result)
        return result
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入视频
            
        Returns:
            x_reconstructed: 重建的视频
            mu: 潜在空间的均值
            log_var: 潜在空间的对数方差
        """
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_reconstructed = self.decode(z)
        
        return x_reconstructed, mu, log_var
