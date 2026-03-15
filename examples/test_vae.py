import torch
from wan.models.vae import VideoVAE

# 创建VAE模型
vae = VideoVAE()

# 创建测试输入：batch_size=1, channels=3, time=16, height=64, width=64
test_input = torch.randn(1, 3, 16, 64, 64)

print("测试VAE编码和解码功能...")
print(f"输入形状: {test_input.shape}")

# 前向传播
with torch.no_grad():
    output, mu, log_var = vae(test_input)

print(f"输出形状: {output.shape}")
print(f"潜在空间均值形状: {mu.shape}")
print(f"潜在空间对数方差形状: {log_var.shape}")

# 验证输出范围
print(f"输出最小值: {output.min().item()}")
print(f"输出最大值: {output.max().item()}")

print("VAE测试成功！")
