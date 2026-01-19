import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class Expert(nn.Module):
    """
    专家网络，实现一个简单的FFN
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
        return x

class MoE(nn.Module):
    """
    Mixture of Experts 架构
    """
    def __init__(self, dim, hidden_dim, num_experts, top_k, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        
        # 创建专家网络
        self.experts = nn.ModuleList([
            Expert(dim, hidden_dim, dropout) for _ in range(num_experts)
        ])
        
        # 门控网络
        self.gate = nn.Linear(dim, num_experts)
        
    def forward(self, x):
        """
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, dim)
        Returns:
            out: 输出张量，形状为 (batch_size, seq_len, dim)
        """
        batch_size, seq_len, dim = x.shape
        
        # 重塑为 (batch_size * seq_len, dim) 以便门控网络处理
        flat_x = rearrange(x, 'b s d -> (b s) d')
        
        # 计算门控分数
        gate_logits = self.gate(flat_x)
        
        # 选择top_k专家
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1)
        
        # 初始化输出
        out = torch.zeros_like(flat_x)
        
        # 对每个样本-序列位置，将其路由到top_k专家
        for i in range(batch_size * seq_len):
            for k in range(self.top_k):
                expert_idx = top_k_indices[i, k]
                weight = top_k_weights[i, k]
                expert_out = self.experts[expert_idx](flat_x[i:i+1])
                out[i:i+1] += weight * expert_out
        
        # 重塑回原始形状
        out = rearrange(out, '(b s) d -> b s d', b=batch_size)
        
        return out

class MoEBlock(nn.Module):
    """
    MoE块，结合LayerNorm和残差连接
    """
    def __init__(self, dim, hidden_dim, num_experts, top_k, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.moe = MoE(dim, hidden_dim, num_experts, top_k, dropout)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.moe(x)
        x = self.dropout(x)
        x = x + residual
        return x
