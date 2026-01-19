import torch
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.moe.moe import MoE, MoEBlock
from src.models.transformer.transformer import Transformer, SpatioTemporalSelfAttention
from src.models.diffusion.diffusion import GaussianDiffusion, UNet
from src.models.multimodal.encoders import TextEncoder, ImageEncoder, MultiModalEncoder
from src.models.wan import WanModel

def test_moe():
    """
    测试MoE架构
    """
    print("Testing MoE architecture...")
    
    # 创建MoE模型
    dim = 512
    hidden_dim = 2048
    num_experts = 8
    top_k = 2
    
    moe = MoE(dim, hidden_dim, num_experts, top_k)
    moe_block = MoEBlock(dim, hidden_dim, num_experts, top_k)
    
    # 创建输入
    x = torch.randn(2, 16, dim)  # (batch_size, seq_len, dim)
    
    # 测试MoE
    out1 = moe(x)
    assert out1.shape == x.shape, f"MoE output shape mismatch: expected {x.shape}, got {out1.shape}"
    
    # 测试MoEBlock
    out2 = moe_block(x)
    assert out2.shape == x.shape, f"MoEBlock output shape mismatch: expected {x.shape}, got {out2.shape}"
    
    print("✓ MoE architecture test passed!")

def test_transformer():
    """
    测试Transformer模块
    """
    print("\nTesting Transformer module...")
    
    # 创建Transformer模型
    dim = 512
    num_heads = 8
    mlp_hidden_dim = 2048
    num_layers = 2
    
    attention = SpatioTemporalSelfAttention(dim, num_heads)
    transformer = Transformer(dim, num_heads, mlp_hidden_dim, num_layers)
    pos_embedding = SpatioTemporalSelfAttention(dim, num_heads)
    
    # 创建输入
    x = torch.randn(2, 16, dim)  # (batch_size, seq_len, dim)
    spatial_size = (64, 64)
    temporal_size = 16
    
    # 测试SpatioTemporalSelfAttention
    out1 = attention(x, spatial_size, temporal_size)
    assert out1.shape == x.shape, f"SpatioTemporalSelfAttention output shape mismatch: expected {x.shape}, got {out1.shape}"
    
    # 测试Transformer
    out2 = transformer(x, spatial_size, temporal_size)
    assert out2.shape == x.shape, f"Transformer output shape mismatch: expected {x.shape}, got {out2.shape}"
    
    print("✓ Transformer module test passed!")

def test_diffusion():
    """
    测试扩散模型
    """
    print("\nTesting Diffusion model...")
    
    # 创建扩散模型
    num_train_timesteps = 1000
    
    diffusion = GaussianDiffusion(num_train_timesteps)
    unet = UNet(dim=64)
    
    # 创建输入
    batch_size = 2
    channels = 3
    temporal_size = 4
    height = 32
    width = 32
    
    x_0 = torch.randn(batch_size, channels, temporal_size, height, width)
    t = torch.randint(0, num_train_timesteps, (batch_size,))
    
    # 测试前向扩散
    x_t, noise = diffusion.forward_diffusion(x_0, t)
    assert x_t.shape == x_0.shape, f"Forward diffusion output shape mismatch: expected {x_0.shape}, got {x_t.shape}"
    
    # 测试UNet
    seq_len = temporal_size * height * width
    x_t_reshaped = x_t.permute(0, 2, 3, 4, 1).reshape(batch_size, seq_len, channels)
    context = torch.randn(batch_size, 512)
    
    out = unet(x_t_reshaped, t, context, (height, width), temporal_size)
    assert out.shape == x_t_reshaped.shape, f"UNet output shape mismatch: expected {x_t_reshaped.shape}, got {out.shape}"
    
    print("✓ Diffusion model test passed!")

def test_multimodal_encoder():
    """
    测试多模态编码器
    """
    print("\nTesting Multi-modal encoder...")
    
    # 创建多模态编码器
    text_encoder = TextEncoder()
    image_encoder = ImageEncoder()
    multi_modal_encoder = MultiModalEncoder()
    
    # 测试文本编码器
    text = ["A cat sitting on a chair", "A dog running in the park"]
    text_embeddings, pooled_text_embeddings = text_encoder(text)
    assert text_embeddings.shape[0] == len(text), f"Text encoder batch size mismatch"
    assert pooled_text_embeddings.shape[0] == len(text), f"Pooled text encoder batch size mismatch"
    
    # 测试图像编码器
    images = torch.randn(2, 3, 224, 224)  # (batch_size, channels, height, width)
    image_embeddings, pooled_image_embeddings = image_encoder(images)
    assert image_embeddings.shape[0] == images.shape[0], f"Image encoder batch size mismatch"
    assert pooled_image_embeddings.shape[0] == images.shape[0], f"Pooled image encoder batch size mismatch"
    
    # 测试多模态编码器
    condition_embeddings1 = multi_modal_encoder(text=text)
    condition_embeddings2 = multi_modal_encoder(images=images)
    condition_embeddings3 = multi_modal_encoder(text=text, images=images)
    
    assert condition_embeddings1.shape == pooled_text_embeddings.shape, f"Multi-modal encoder text output shape mismatch"
    assert condition_embeddings2.shape == pooled_image_embeddings.shape, f"Multi-modal encoder image output shape mismatch"
    assert condition_embeddings3.shape == pooled_text_embeddings.shape, f"Multi-modal encoder combined output shape mismatch"
    
    print("✓ Multi-modal encoder test passed!")

def test_wan_model():
    """
    测试Wan模型主架构
    """
    print("\nTesting Wan model...")
    
    # 创建Wan模型
    model = WanModel(
        dim=512,
        num_heads=8,
        mlp_hidden_dim=2048,
        num_transformer_layers=2,
        num_experts=4,
        top_k=2,
        num_train_timesteps=1000
    )
    
    # 测试模型前向传播
    batch_size = 1
    seq_len = 16 * 64 * 64  # temporal_size * height * width
    dim = 512
    
    x = torch.randn(batch_size, seq_len, dim)
    t = torch.randint(0, 1000, (batch_size,))
    context = torch.randn(batch_size, dim)
    spatial_size = (64, 64)
    temporal_size = 16
    
    out = model(x, t, context, spatial_size, temporal_size)
    assert out.shape == x.shape, f"Wan model output shape mismatch: expected {x.shape}, got {out.shape}"
    
    # 测试train_step
    video = torch.randn(batch_size, 3, temporal_size, spatial_size[0], spatial_size[1])
    text = ["A cat sitting on a chair"]
    
    loss = model.train_step(video, text=text)
    assert isinstance(loss, torch.Tensor), f"Loss should be a tensor, got {type(loss)}"
    
    print("✓ Wan model test passed!")

def test_model_components():
    """
    测试所有模型组件
    """
    print("=" * 60)
    print("Testing all model components...")
    print("=" * 60)
    
    try:
        test_moe()
        test_transformer()
        test_diffusion()
        test_multimodal_encoder()
        test_wan_model()
        
        print("\n" + "=" * 60)
        print("✓ All tests passed! The model components are working correctly.")
        print("=" * 60)
        return True
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        print("=" * 60)
        return False

if __name__ == "__main__":
    test_model_components()
