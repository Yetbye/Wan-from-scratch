"""
Wan - 重构项目使用示例

本脚本展示如何使用Text-to-Video和Image-to-Video功能生成视频
"""

import torch
from wan.inference.text2video import TextToVideo
from wan.inference.image2video import ImageToVideo
from wan.utils.video_utils import save_video, preprocess_text

# 创建输出目录
import os
os.makedirs("output", exist_ok=True)

print("Wan - 重构项目使用示例")
print("=" * 50)

# 测试Text-to-Video
print("\n1. 测试Text-to-Video功能")
print("-" * 30)

# 创建TextToVideo模型
t2v = TextToVideo()

# 准备文本输入
text = "一只猫在草地上奔跑"
print(f"输入文本: {text}")

# 预处理文本（实际应用中需要使用真实的文本编码）
tokens = preprocess_text(text)
tokens = tokens.unsqueeze(0)  # 添加batch维度
print(f"文本输入形状: {tokens.shape}")

# 生成视频
print("正在生成视频...")
with torch.no_grad():
    video = t2v.generate(tokens, num_steps=50)

print(f"生成的视频形状: {video.shape}")

# 保存视频
try:
    save_video(video[0], "output/text2video_result.mp4")
    print("Text-to-Video视频已保存到: output/text2video_result.mp4")
except Exception as e:
    print(f"视频保存失败: {e}")

# 测试Image-to-Video
print("\n2. 测试Image-to-Video功能")
print("-" * 30)

# 创建ImageToVideo模型
i2v = ImageToVideo()

# 准备图像输入（使用随机生成的图像作为示例）
image = torch.randn(1, 3, 64, 64)
print(f"图像输入形状: {image.shape}")

# 生成视频
print("正在生成视频...")
with torch.no_grad():
    video = i2v.generate(image, num_steps=50)

print(f"生成的视频形状: {video.shape}")

# 保存视频
try:
    save_video(video[0], "output/image2video_result.mp4")
    print("Image-to-Video视频已保存到: output/image2video_result.mp4")
except Exception as e:
    print(f"视频保存失败: {e}")

print("\n示例运行完成！")
