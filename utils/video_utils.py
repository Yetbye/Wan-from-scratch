import torch
import cv2
import numpy as np
from PIL import Image
import os

def save_video(video, path, fps=24):
    """
    保存视频
    
    Args:
        video: 视频张量，形状为 [channels, time, height, width]
        path: 保存路径
        fps: 帧率
    """
    # 确保路径存在
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # 转换为 numpy 数组
    video = video.cpu().detach().numpy()
    
    # 调整形状为 [time, height, width, channels]
    video = np.transpose(video, (1, 2, 3, 0))
    
    # 转换为 0-255 范围
    video = (video * 255).astype(np.uint8)
    
    # 获取视频参数
    time, height, width, channels = video.shape
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    
    # 写入帧
    for i in range(time):
        frame = video[i]
        # 转换 RGB 为 BGR
        if channels == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame)
    
    # 释放资源
    out.release()
    print(f"视频已保存到: {path}")

def load_image(path, size=(64, 64)):
    """
    加载图像
    
    Args:
        path: 图像路径
        size: 目标大小
        
    Returns:
        图像张量，形状为 [channels, height, width]
    """
    image = Image.open(path).convert('RGB')
    image = image.resize(size)
    image = np.array(image) / 255.0
    image = torch.from_numpy(image).permute(2, 0, 1).float()
    return image

def preprocess_text(text, vocab_size=10000, max_length=10):
    """
    预处理文本
    
    Args:
        text: 文本字符串
        vocab_size: 词汇表大小
        max_length: 最大长度
        
    Returns:
        文本张量，形状为 [max_length]
    """
    # 这里使用简化的文本预处理，实际应用中需要使用真实的分词和编码
    # 这里仅作为示例
    tokens = torch.randint(0, vocab_size, (max_length,))
    return tokens

def visualize_video(video, save_path=None):
    """
    可视化视频
    
    Args:
        video: 视频张量，形状为 [channels, time, height, width]
        save_path: 保存路径，如果为None则不保存
        
    Returns:
        视频帧列表
    """
    # 转换为 numpy 数组
    video = video.cpu().detach().numpy()
    
    # 调整形状为 [time, height, width, channels]
    video = np.transpose(video, (1, 2, 3, 0))
    
    # 转换为 0-255 范围
    video = (video * 255).astype(np.uint8)
    
    frames = []
    for i in range(video.shape[0]):
        frame = video[i]
        frames.append(frame)
        
        if save_path:
            # 确保路径存在
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # 保存帧
            frame_path = f"{save_path}_frame_{i}.png"
            Image.fromarray(frame).save(frame_path)
    
    return frames

def calculate_metrics(video1, video2):
    """
    计算视频之间的指标
    
    Args:
        video1: 第一个视频张量
        video2: 第二个视频张量
        
    Returns:
        psnr: 峰值信噪比
        mse: 均方误差
    """
    # 计算 MSE
    mse = torch.mean((video1 - video2) ** 2).item()
    
    # 计算 PSNR
    if mse > 0:
        psnr = 10 * torch.log10(1.0 / mse).item()
    else:
        psnr = float('inf')
    
    return psnr, mse
