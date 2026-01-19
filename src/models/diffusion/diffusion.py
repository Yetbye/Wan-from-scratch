import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class GaussianDiffusion(nn.Module):
    """
    高斯扩散模型，实现前向扩散和逆向采样
    """
    def __init__(self, num_train_timesteps=1000, beta_start=1e-4, beta_end=2e-2, beta_schedule='linear'):
        super().__init__()
        self.num_train_timesteps = num_train_timesteps
        
        # 定义噪声调度
        if beta_schedule == 'linear':
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == 'cosine':
            # cosine schedule from Improved Denoising Diffusion Probabilistic Models
            self.betas = self._cosine_beta_schedule(num_train_timesteps)
        else:
            raise ValueError(f'Unknown beta schedule: {beta_schedule}')
        
        # 计算alpha相关参数
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
    
    def _cosine_beta_schedule(self, num_train_timesteps, s=0.008):
        """
        Cosine beta schedule
        """
        steps = num_train_timesteps + 1
        x = torch.linspace(0, num_train_timesteps, steps)
        alphas_cumprod = torch.cos(((x / num_train_timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def forward_diffusion(self, x_0, t, noise=None):
        """
        前向扩散过程，向x_0添加t步噪声
        Args:
            x_0: 原始数据，形状为 (batch_size, channels, temporal_size, height, width)
            t: 时间步，形状为 (batch_size,)
            noise: 可选的噪声张量，默认使用标准高斯噪声
        Returns:
            x_t: 加噪后的数据，形状与x_0相同
            noise: 使用的噪声，形状与x_0相同
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        # 获取对应时间步的参数
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1, 1)
        
        # 计算x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * noise
        x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
        
        return x_t, noise
    
    def p_sample(self, model, x_t, t, context, spatial_size, temporal_size):
        """
        逆向采样的一步，从x_t采样x_{t-1}
        Args:
            model: 去噪模型
            x_t: 当前时刻的数据，形状为 (batch_size, channels, temporal_size, height, width)
            t: 当前时间步，形状为 (batch_size,)
            context: 条件上下文，形状为 (batch_size, context_dim)
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
        Returns:
            x_prev: 前一时刻的数据，形状与x_t相同
        """
        # 重塑输入以便模型处理
        batch_size, channels, temporal_size, height, width = x_t.shape
        x_t_reshaped = rearrange(x_t, 'b c t h w -> b (t h w) c')
        
        # 预测噪声
        predicted_noise = model(x_t_reshaped, t, context, spatial_size, temporal_size)
        
        # 重塑回原始形状
        predicted_noise = rearrange(predicted_noise, 'b (t h w) c -> b c t h w', 
                                    t=temporal_size, h=height, w=width)
        
        # 计算均值和方差
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1, 1)
        alphas_t = self.alphas[t].view(-1, 1, 1, 1, 1)
        posterior_variance_t = self.posterior_variance[t].view(-1, 1, 1, 1, 1)
        
        # 计算均值
        mu_prev = (1 / sqrt_alphas_cumprod_t) * (x_t - (sqrt_one_minus_alphas_cumprod_t ** 2 / sqrt_one_minus_alphas_cumprod_t) * predicted_noise)
        
        # 生成x_prev
        if t[0] == 0:
            x_prev = mu_prev
        else:
            noise = torch.randn_like(x_t)
            x_prev = mu_prev + torch.sqrt(posterior_variance_t) * noise
        
        return x_prev
    
    def p_sample_loop(self, model, shape, context, spatial_size, temporal_size, num_inference_steps=None):
        """
        完整的逆向采样过程
        Args:
            model: 去噪模型
            shape: 输出形状，(batch_size, channels, temporal_size, height, width)
            context: 条件上下文，形状为 (batch_size, context_dim)
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
            num_inference_steps: 推理步数，默认使用训练时的步数
        Returns:
            x_0: 生成的数据，形状与shape相同
        """
        batch_size = shape[0]
        device = context.device
        
        # 初始化x_T为随机噪声
        x_t = torch.randn(shape, device=device)
        
        # 设置推理步数
        if num_inference_steps is None:
            num_inference_steps = self.num_train_timesteps
            timesteps = torch.arange(self.num_train_timesteps - 1, -1, -1, device=device)
        else:
            # 使用线性插值调整时间步
            step_ratio = self.num_train_timesteps // num_inference_steps
            timesteps = torch.arange(self.num_train_timesteps - 1, -1, -step_ratio, device=device)
        
        # 逆向采样循环
        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x_t = self.p_sample(model, x_t, t_batch, context, spatial_size, temporal_size)
        
        return x_t

class UNetBlock(nn.Module):
    """
    UNet中的一个基本块，结合卷积和注意力
    """
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = nn.Conv3d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()
    
    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        x = self.act(x)
        return x

class UNet(nn.Module):
    """
    简单的3D UNet，用于视频去噪
    """
    def __init__(self, dim, dim_mults=(1, 2, 4, 8)):
        super().__init__()
        self.dim = dim
        
        # 输入投影
        self.input_proj = nn.Conv3d(3, dim, 3, padding=1)
        
        # 时间嵌入
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )
        
        # 构建UNet的编码器和解码器
        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.downsample = nn.ModuleList()
        self.upsample = nn.ModuleList()
        
        # 编码器
        for mult in dim_mults:
            dim_out = dim * mult
            self.encoder_blocks.append(nn.ModuleList([
                UNetBlock(dim, dim_out),
                UNetBlock(dim_out, dim_out)
            ]))
            self.downsample.append(nn.Conv3d(dim_out, dim_out, 2, stride=2))
            dim = dim_out
        
        # 瓶颈
        self.bottleneck = nn.ModuleList([
            UNetBlock(dim, dim * 2),
            UNetBlock(dim * 2, dim * 2),
            UNetBlock(dim * 2, dim)
        ])
        
        # 解码器
        for mult in reversed(dim_mults):
            dim_out = dim * mult
            self.decoder_blocks.append(nn.ModuleList([
                UNetBlock(dim * 2, dim_out),
                UNetBlock(dim_out, dim_out),
                UNetBlock(dim_out, dim)
            ]))
            self.upsample.append(nn.ConvTranspose3d(dim, dim, 2, stride=2))
            dim = dim
        
        # 输出投影
        self.output_proj = nn.Conv3d(dim, 3, 3, padding=1)
    
    def forward(self, x, t, context, spatial_size, temporal_size):
        """
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, dim)
            t: 时间步，形状为 (batch_size,)
            context: 条件上下文，形状为 (batch_size, context_dim)
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
        Returns:
            out: 输出张量，形状为 (batch_size, seq_len, dim)
        """
        # 重塑输入以便3D卷积处理
        batch_size, seq_len, dim = x.shape
        height, width = spatial_size
        x = rearrange(x, 'b (t h w) c -> b c t h w', t=temporal_size, h=height, w=width)
        
        # 输入投影
        x = self.input_proj(x)
        
        # 计算时间嵌入
        t_emb = self.time_mlp(t)
        t_emb = rearrange(t_emb, 'b c -> b c 1 1 1')
        
        # 编码器前向传播
        residuals = []
        for blocks, downsample in zip(self.encoder_blocks, self.downsample):
            for block in blocks:
                x = block(x)
                x = x + t_emb
            residuals.append(x)
            x = downsample(x)
        
        # 瓶颈
        for block in self.bottleneck:
            x = block(x)
            x = x + t_emb
        
        # 解码器前向传播
        for blocks, upsample, residual in zip(self.decoder_blocks, self.upsample, reversed(residuals)):
            x = upsample(x)
            x = torch.cat([x, residual], dim=1)
            for block in blocks:
                x = block(x)
                x = x + t_emb
        
        # 输出投影
        x = self.output_proj(x)
        
        # 重塑回原始形状
        x = rearrange(x, 'b c t h w -> b (t h w) c')
        
        return x
