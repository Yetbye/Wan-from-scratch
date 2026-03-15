import torch
from wan.models.diffusion import DiffusionModel

# 创建扩散模型
diffusion = DiffusionModel()

# 创建测试输入：batch_size=1, latent_dim=256
test_input = torch.randn(1, 256)

print("测试扩散模型功能...")
print(f"输入形状: {test_input.shape}")

# 测试前向扩散
with torch.no_grad():
    t = torch.randint(0, diffusion.num_steps, (1,))
    x_t, noise = diffusion.forward_diffusion(test_input, t)
    print(f"前向扩散后的形状: {x_t.shape}")

# 测试噪声预测
with torch.no_grad():
    noise_pred = diffusion.predict_noise(x_t, t)
    print(f"噪声预测形状: {noise_pred.shape}")

# 测试反向采样
with torch.no_grad():
    x_T = torch.randn(1, 256)
    x_0 = diffusion.reverse_sample(x_T, num_steps=100)
    print(f"反向采样后的形状: {x_0.shape}")

print("扩散模型测试成功！")
