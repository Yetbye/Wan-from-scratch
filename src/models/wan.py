import torch
import torch.nn as nn
from einops import rearrange

from .moe.moe import MoEBlock
from .transformer.transformer import Transformer, SpatioTemporalPositionEmbedding
from .diffusion.diffusion import GaussianDiffusion, UNet
from .multimodal.encoders import MultiModalEncoder

class WanModel(nn.Module):
    """
    Wan模型主架构，整合多模态编码器、Transformer、MoE架构和扩散模型
    """
    def __init__(self, 
                 dim=512, 
                 num_heads=8, 
                 mlp_hidden_dim=2048,
                 num_transformer_layers=12,
                 num_experts=8,
                 top_k=2,
                 num_train_timesteps=1000,
                 beta_schedule='linear',
                 text_model_name="openai/clip-vit-base-patch32",
                 image_model_name="openai/clip-vit-base-patch32"):
        super().__init__()
        
        # 多模态编码器
        self.multi_modal_encoder = MultiModalEncoder(text_model_name, image_model_name)
        
        # 条件投影层，将多模态嵌入投影到模型维度
        self.condition_proj = nn.Linear(self.multi_modal_encoder.dim, dim)
        
        # 时空位置编码
        self.spatial_size = (64, 64)  # 默认空间尺寸，可根据输入调整
        self.temporal_size = 16  # 默认时间尺寸，可根据输入调整
        self.pos_embedding = SpatioTemporalPositionEmbedding(dim, self.spatial_size, self.temporal_size)
        
        # Transformer编码器
        self.transformer = Transformer(
            dim=dim,
            num_heads=num_heads,
            mlp_hidden_dim=mlp_hidden_dim,
            num_layers=num_transformer_layers
        )
        
        # MoE块
        self.moe_block = MoEBlock(
            dim=dim,
            hidden_dim=mlp_hidden_dim,
            num_experts=num_experts,
            top_k=top_k
        )
        
        # 3D UNet去噪模型
        self.unet = UNet(dim=dim)
        
        # 扩散模型
        self.diffusion = GaussianDiffusion(
            num_train_timesteps=num_train_timesteps,
            beta_schedule=beta_schedule
        )
        
        # 输入投影层，将视频帧投影到模型维度
        self.input_proj = nn.Linear(3, dim)
        
        # 输出投影层，将模型输出投影回视频帧
        self.output_proj = nn.Linear(dim, 3)
    
    def forward(self, x, t, context, spatial_size, temporal_size):
        """
        前向传播，用于训练扩散模型
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, dim)
            t: 时间步，形状为 (batch_size,)
            context: 条件嵌入，形状为 (batch_size, dim)
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
        Returns:
            predicted_noise: 预测的噪声，形状为 (batch_size, seq_len, dim)
        """
        # 将条件嵌入广播到序列长度
        batch_size, seq_len, dim = x.shape
        context = context.unsqueeze(1).repeat(1, seq_len, 1)
        
        # 输入嵌入
        x = x + context
        
        # 位置编码
        x = self.pos_embedding(x)
        
        # Transformer编码
        x = self.transformer(x, spatial_size, temporal_size)
        
        # MoE处理
        x = self.moe_block(x)
        
        # UNet去噪
        x = self.unet(x, t, context, spatial_size, temporal_size)
        
        return x
    
    def encode_condition(self, text=None, images=None):
        """
        编码条件
        Args:
            text: 文本列表，形状为 (batch_size,)
            images: 图像张量，形状为 (batch_size, channels, height, width)
        Returns:
            condition_embeddings: 条件嵌入，形状为 (batch_size, dim)
        """
        # 使用多模态编码器获取条件嵌入
        condition_embeddings = self.multi_modal_encoder(text, images)
        
        # 投影到模型维度
        condition_embeddings = self.condition_proj(condition_embeddings)
        
        return condition_embeddings
    
    def generate(self, text=None, images=None, batch_size=1, spatial_size=(64, 64), temporal_size=16, num_inference_steps=50):
        """
        生成视频
        Args:
            text: 文本列表，形状为 (batch_size,)
            images: 图像张量，形状为 (batch_size, channels, height, width)
            batch_size: 批量大小
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
            num_inference_steps: 推理步数
        Returns:
            video: 生成的视频，形状为 (batch_size, channels, temporal_size, height, width)
        """
        # 编码条件
        condition_embeddings = self.encode_condition(text, images)
        
        # 设置设备
        device = condition_embeddings.device
        
        # 生成视频
        video_shape = (batch_size, 3, temporal_size, spatial_size[0], spatial_size[1])
        video = self.diffusion.p_sample_loop(
            model=self,
            shape=video_shape,
            context=condition_embeddings,
            spatial_size=spatial_size,
            temporal_size=temporal_size,
            num_inference_steps=num_inference_steps
        )
        
        return video
    
    def train_step(self, x_0, text=None, images=None):
        """
        训练步骤
        Args:
            x_0: 原始视频，形状为 (batch_size, channels, temporal_size, height, width)
            text: 文本列表，形状为 (batch_size,)
            images: 图像张量，形状为 (batch_size, channels, height, width)
        Returns:
            loss: 损失值
        """
        # 获取批量大小和视频尺寸
        batch_size, channels, temporal_size, height, width = x_0.shape
        spatial_size = (height, width)
        
        # 编码条件
        condition_embeddings = self.encode_condition(text, images)
        
        # 随机采样时间步
        t = torch.randint(0, self.diffusion.num_train_timesteps, (batch_size,), device=x_0.device)
        
        # 前向扩散
        x_t, noise = self.diffusion.forward_diffusion(x_0, t)
        
        # 重塑输入以便模型处理
        x_t_reshaped = rearrange(x_t, 'b c t h w -> b (t h w) c')
        
        # 预测噪声
        predicted_noise = self(x_t_reshaped, t, condition_embeddings, spatial_size, temporal_size)
        
        # 重塑回原始形状
        predicted_noise = rearrange(predicted_noise, 'b (t h w) c -> b c t h w', 
                                    t=temporal_size, h=height, w=width)
        
        # 计算损失
        loss = nn.functional.mse_loss(predicted_noise, noise)
        
        return loss
