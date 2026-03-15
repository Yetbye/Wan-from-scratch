import torch
from wan.inference.image2video import ImageToVideo

# 创建ImageToVideo模型
i2v = ImageToVideo()

# 创建测试输入：batch_size=1, channels=3, height=64, width=64
image_input = torch.randn(1, 3, 64, 64)

print("测试Image-to-Video功能...")
print(f"图像输入形状: {image_input.shape}")

# 生成视频
with torch.no_grad():
    video = i2v.generate(image_input, num_steps=50)

print(f"生成的视频形状: {video.shape}")
print(f"视频通道数: {video.shape[1]}")
print(f"视频时间长度: {video.shape[2]}")
print(f"视频高度: {video.shape[3]}")
print(f"视频宽度: {video.shape[4]}")

print("Image-to-Video测试成功！")
