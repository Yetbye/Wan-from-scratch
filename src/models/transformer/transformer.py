import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

class SpatioTemporalSelfAttention(nn.Module):
    """
    时空自注意力机制，处理视频数据的时间、高度和宽度维度
    """
    def __init__(self, dim, num_heads, qkv_bias=True, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        
        self.scale = self.head_dim ** -0.5
        
        # QKV投影
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x, spatial_size, temporal_size):
        """
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, dim)
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
        Returns:
            out: 输出张量，形状为 (batch_size, seq_len, dim)
        """
        batch_size, seq_len, dim = x.shape
        height, width = spatial_size
        
        # 计算QKV
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 每个形状为 (batch_size, num_heads, seq_len, head_dim)
        
        # 计算注意力分数
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (batch_size, num_heads, seq_len, seq_len)
        
        # 重塑为时空维度，以便应用掩码（可选）
        # 这里暂时不使用掩码，因为视频生成任务通常不需要因果掩码
        
        # 应用softmax和dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # 计算注意力输出
        out = attn @ v  # (batch_size, num_heads, seq_len, head_dim)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, dim)
        
        # 投影输出
        out = self.proj(out)
        out = self.dropout(out)
        
        return out

class FeedForward(nn.Module):
    """
    前馈神经网络
    """
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class SpatioTemporalPositionEmbedding(nn.Module):
    """
    时空位置编码
    """
    def __init__(self, dim, spatial_size, temporal_size):
        super().__init__()
        self.dim = dim
        self.spatial_size = spatial_size
        self.temporal_size = temporal_size
        
        # 创建位置编码
        h, w = spatial_size
        self.position_embedding = nn.Parameter(torch.zeros(1, temporal_size * h * w, dim))
        
    def forward(self, x):
        """
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, dim)
        Returns:
            out: 输出张量，形状为 (batch_size, seq_len, dim)
        """
        return x + self.position_embedding

class TransformerLayer(nn.Module):
    """
    Transformer层，结合时空自注意力和前馈神经网络
    """
    def __init__(self, dim, num_heads, mlp_hidden_dim, qkv_bias=True, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SpatioTemporalSelfAttention(dim, num_heads, qkv_bias, dropout)
        self.dropout1 = nn.Dropout(dropout)
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_hidden_dim, dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, spatial_size, temporal_size):
        """
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, dim)
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
        Returns:
            out: 输出张量，形状为 (batch_size, seq_len, dim)
        """
        # 注意力子层
        residual = x
        x = self.norm1(x)
        x = self.attn(x, spatial_size, temporal_size)
        x = self.dropout1(x)
        x = x + residual
        
        # 前馈子层
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.dropout2(x)
        x = x + residual
        
        return x

class Transformer(nn.Module):
    """
    Transformer模型，由多个Transformer层组成
    """
    def __init__(self, dim, num_heads, mlp_hidden_dim, num_layers, qkv_bias=True, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerLayer(dim, num_heads, mlp_hidden_dim, qkv_bias, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(self, x, spatial_size, temporal_size):
        """
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, dim)
            spatial_size: 空间尺寸，(height, width)
            temporal_size: 时间尺寸
        Returns:
            out: 输出张量，形状为 (batch_size, seq_len, dim)
        """
        for layer in self.layers:
            x = layer(x, spatial_size, temporal_size)
        return x
