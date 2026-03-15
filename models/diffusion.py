import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffusionModel(nn.Module):
    """
    简化的扩散模型核心
    用于视频生成，实现前向扩散和反向采样过程
    """
    
    def __init__(self, latent_dim=256, hidden_dim=512, num_steps=1000):
        """
        初始化DiffusionModel
        
        Args:
            latent_dim: 潜在空间的维度
            hidden_dim: 隐藏层维度
            num_steps: 扩散步数
        """
        super(DiffusionModel, self).__init__()
        
        self.latent_dim = latent_dim
        self.num_steps = num_steps
        
        # 定义beta schedule
        self.beta = self._cosine_beta_schedule(num_steps)
        self.alpha = 1.0 - self.beta
        self.alpha_cumprod = torch.cumprod(self.alpha, dim=0)
        
        # 预测网络
        self.network = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),  # +1 for time step embedding
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
    
    def _cosine_beta_schedule(self, num_steps, s=0.008):
        """
        余弦调度的beta值
        
        Args:
            num_steps: 扩散步数
            s: 平滑参数
            
        Returns:
            beta值列表
        """
        steps = torch.linspace(0, num_steps, num_steps)
        x = steps / num_steps
        beta = torch.cos((x + s) / (1 + s) * torch.pi / 2) ** 2
        beta = beta / beta[-1]
        beta = 0.0001 + (0.02 - 0.0001) * beta
        return beta
    
    def forward_diffusion(self, x_0, t):
        """
        前向扩散过程
        
        Args:
            x_0: 初始潜在向量
            t: 时间步
            
        Returns:
            x_t: 扩散后的潜在向量
            noise: 添加的噪声
        """
        noise = torch.randn_like(x_0)
        alpha_cumprod_t = self.alpha_cumprod[t].view(-1, 1)
        x_t = torch.sqrt(alpha_cumprod_t) * x_0 + torch.sqrt(1 - alpha_cumprod_t) * noise
        return x_t, noise
    
    def predict_noise(self, x_t, t):
        """
        预测噪声
        
        Args:
            x_t: 扩散后的潜在向量
            t: 时间步
            
        Returns:
            predicted_noise: 预测的噪声
        """
        # 时间步嵌入
        t_emb = t.float() / self.num_steps
        t_emb = t_emb.view(-1, 1).repeat(1, x_t.shape[1])
        
        # 拼接输入
        input = torch.cat([x_t, t_emb], dim=1)
        
        # 预测噪声
        predicted_noise = self.network(input)
        return predicted_noise
    
    def reverse_sample(self, x_T, num_steps=None):
        """
        反向采样过程
        
        Args:
            x_T: 纯噪声输入
            num_steps: 采样步数，默认为num_steps
            
        Returns:
            x_0: 生成的潜在向量
        """
        if num_steps is None:
            num_steps = self.num_steps
        
        x_t = x_T
        for t in reversed(range(num_steps)):
            # 预测噪声
            noise_pred = self.predict_noise(x_t, torch.tensor([t]).to(x_t.device))
            
            # 计算系数
            alpha_t = self.alpha[t]
            alpha_cumprod_t = self.alpha_cumprod[t]
            alpha_cumprod_t_prev = self.alpha_cumprod[t-1] if t > 0 else 1.0
            
            # 计算均值和方差
            mean = (x_t - (1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t) * noise_pred) / torch.sqrt(alpha_t)
            if t > 0:
                variance = (1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t) * (1 - alpha_t)
                noise = torch.randn_like(x_t)
                x_t = mean + torch.sqrt(variance) * noise
            else:
                x_t = mean
        
        return x_t
    
    def forward(self, x_0, t):
        """
        前向传播
        
        Args:
            x_0: 初始潜在向量
            t: 时间步
            
        Returns:
            noise_pred: 预测的噪声
            noise: 真实的噪声
        """
        x_t, noise = self.forward_diffusion(x_0, t)
        noise_pred = self.predict_noise(x_t, t)
        return noise_pred, noise
