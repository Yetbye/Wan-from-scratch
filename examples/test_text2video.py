import torch
from wan.inference.text2video import TextToVideo

# 创建TextToVideo模型
t2v = TextToVideo()

# 创建测试输入：batch_size=1, seq_len=10
# 这里使用随机整数作为文本输入，实际应用中需要使用真实的文本编码
text_input = torch.randint(0, 10000, (1, 10))

print("测试Text-to-Video功能...")
print(f"文本输入形状: {text_input.shape}")

# 生成视频
with torch.no_grad():
    video = t2v.generate(text_input, num_steps=50)

print(f"生成的视频形状: {video.shape}")
print(f"视频通道数: {video.shape[1]}")
print(f"视频时间长度: {video.shape[2]}")
print(f"视频高度: {video.shape[3]}")
print(f"视频宽度: {video.shape[4]}")

print("Text-to-Video测试成功！")
