import torch
from wan.utils.video_utils import save_video, preprocess_text, calculate_metrics

# 测试工具函数
print("测试工具函数...")

# 测试文本预处理
text = "一只猫在草地上奔跑"
tokens = preprocess_text(text)
print(f"文本预处理结果形状: {tokens.shape}")

# 测试指标计算
video1 = torch.randn(3, 16, 64, 64)
video2 = torch.randn(3, 16, 64, 64)
psnr, mse = calculate_metrics(video1, video2)
print(f"PSNR: {psnr:.2f}, MSE: {mse:.4f}")

# 测试视频保存
print("测试视频保存...")
try:
    save_video(video1, "output/test_video.mp4")
    print("视频保存成功！")
except Exception as e:
    print(f"视频保存失败: {e}")

print("工具函数测试成功！")
