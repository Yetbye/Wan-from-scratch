import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import Optional, List, Dict, Any
from ..models.wan import WanModel
from ..data.transforms import get_image_transforms

class VideoGenerationPipeline:
    """
    视频生成流水线，用于生成视频
    """
    def __init__(self, 
                 model: WanModel,
                 device: str = "cuda"):
        """
        Args:
            model: 训练好的Wan模型
            device: 推理设备
        """
        self.model = model
        self.device = device
        
        # 移动模型到设备
        self.model.to(self.device)
        self.model.eval()
        
        # 获取图像变换
        self.image_transform = get_image_transforms(
            spatial_size=(64, 64),
            normalize=True,
            is_train=False
        )
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        预处理图像
        Args:
            image_path: 图像路径
        Returns:
            image: 预处理后的图像张量，形状为 (channels, height, width)
        """
        # 加载图像
        image = cv2.imread(image_path)
        # 转换颜色空间，从BGR到RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32)
        
        # 应用变换
        image = self.image_transform(image)
        
        # 转换为张量
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        return image
    
    def generate_video_from_text(self, 
                                 prompt: str, 
                                 batch_size: int = 1,
                                 spatial_size: tuple = (64, 64),
                                 temporal_size: int = 16,
                                 num_inference_steps: int = 50) -> List[np.ndarray]:
        """
        从文本生成视频
        Args:
            prompt: 文本提示
            batch_size: 批量大小
            spatial_size: 空间尺寸 (height, width)
            temporal_size: 时间尺寸（帧数）
            num_inference_steps: 推理步数
        Returns:
            videos: 生成的视频列表，每个视频的形状为 (temporal_size, height, width, channels)
        """
        with torch.no_grad():
            # 生成视频
            videos = self.model.generate(
                text=[prompt] * batch_size,
                batch_size=batch_size,
                spatial_size=spatial_size,
                temporal_size=temporal_size,
                num_inference_steps=num_inference_steps
            )
            
            # 将视频转换为numpy数组
            videos = videos.cpu().numpy()
            
            # 后处理
            processed_videos = []
            for video in videos:
                # 从 (channels, temporal_size, height, width) 转换为 (temporal_size, height, width, channels)
                video = np.transpose(video, (1, 2, 3, 0))
                # 反归一化
                video = (video * 0.5 + 0.5) * 255.0
                video = video.astype(np.uint8)
                processed_videos.append(video)
            
            return processed_videos
    
    def generate_video_from_image(self, 
                                  image_path: str, 
                                  batch_size: int = 1,
                                  spatial_size: tuple = (64, 64),
                                  temporal_size: int = 16,
                                  num_inference_steps: int = 50) -> List[np.ndarray]:
        """
        从图像生成视频
        Args:
            image_path: 图像路径
            batch_size: 批量大小
            spatial_size: 空间尺寸 (height, width)
            temporal_size: 时间尺寸（帧数）
            num_inference_steps: 推理步数
        Returns:
            videos: 生成的视频列表，每个视频的形状为 (temporal_size, height, width, channels)
        """
        # 预处理图像
        image = self.preprocess_image(image_path)
        image = image.unsqueeze(0).repeat(batch_size, 1, 1, 1).to(self.device)
        
        with torch.no_grad():
            # 生成视频
            videos = self.model.generate(
                images=image,
                batch_size=batch_size,
                spatial_size=spatial_size,
                temporal_size=temporal_size,
                num_inference_steps=num_inference_steps
            )
            
            # 将视频转换为numpy数组
            videos = videos.cpu().numpy()
            
            # 后处理
            processed_videos = []
            for video in videos:
                # 从 (channels, temporal_size, height, width) 转换为 (temporal_size, height, width, channels)
                video = np.transpose(video, (1, 2, 3, 0))
                # 反归一化
                video = (video * 0.5 + 0.5) * 255.0
                video = video.astype(np.uint8)
                processed_videos.append(video)
            
            return processed_videos
    
    def generate_video_from_text_and_image(self, 
                                           prompt: str,
                                           image_path: str,
                                           batch_size: int = 1,
                                           spatial_size: tuple = (64, 64),
                                           temporal_size: int = 16,
                                           num_inference_steps: int = 50) -> List[np.ndarray]:
        """
        从文本和图像生成视频
        Args:
            prompt: 文本提示
            image_path: 图像路径
            batch_size: 批量大小
            spatial_size: 空间尺寸 (height, width)
            temporal_size: 时间尺寸（帧数）
            num_inference_steps: 推理步数
        Returns:
            videos: 生成的视频列表，每个视频的形状为 (temporal_size, height, width, channels)
        """
        # 预处理图像
        image = self.preprocess_image(image_path)
        image = image.unsqueeze(0).repeat(batch_size, 1, 1, 1).to(self.device)
        
        with torch.no_grad():
            # 生成视频
            videos = self.model.generate(
                text=[prompt] * batch_size,
                images=image,
                batch_size=batch_size,
                spatial_size=spatial_size,
                temporal_size=temporal_size,
                num_inference_steps=num_inference_steps
            )
            
            # 将视频转换为numpy数组
            videos = videos.cpu().numpy()
            
            # 后处理
            processed_videos = []
            for video in videos:
                # 从 (channels, temporal_size, height, width) 转换为 (temporal_size, height, width, channels)
                video = np.transpose(video, (1, 2, 3, 0))
                # 反归一化
                video = (video * 0.5 + 0.5) * 255.0
                video = video.astype(np.uint8)
                processed_videos.append(video)
            
            return processed_videos
    
    def save_video(self, video: np.ndarray, output_path: str, fps: int = 10):
        """
        保存视频
        Args:
            video: 视频数组，形状为 (temporal_size, height, width, channels)
            output_path: 输出路径
            fps: 帧率
        """
        temporal_size, height, width, channels = video.shape
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # 写入帧
        for i in range(temporal_size):
            # 转换颜色空间，从RGB到BGR
            frame = cv2.cvtColor(video[i], cv2.COLOR_RGB2BGR)
            out.write(frame)
        
        # 释放资源
        out.release()

class VideoSampler:
    """
    视频采样器，用于从视频中采样帧
    """
    def __init__(self, 
                 temporal_size: int = 16,
                 frame_step: int = 2):
        """
        Args:
            temporal_size: 采样的帧数
            frame_step: 帧采样步长
        """
        self.temporal_size = temporal_size
        self.frame_step = frame_step
    
    def sample(self, video_path: str) -> np.ndarray:
        """
        从视频中采样帧
        Args:
            video_path: 视频路径
        Returns:
            sampled_frames: 采样的帧，形状为 (temporal_size, height, width, channels)
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        # 获取视频总帧数
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 计算采样间隔
        if total_frames < self.temporal_size * self.frame_step:
            # 如果视频帧数不足，重复采样
            indices = np.arange(0, total_frames, 1)
            indices = np.pad(indices, (0, self.temporal_size - len(indices)), 'wrap')
        else:
            # 均匀采样
            start = np.random.randint(0, total_frames - self.temporal_size * self.frame_step + 1)
            indices = np.arange(start, start + self.temporal_size * self.frame_step, self.frame_step)
        
        # 读取采样帧
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                # 转换颜色空间，从BGR到RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        
        cap.release()
        
        # 转换为numpy数组
        sampled_frames = np.array(frames, dtype=np.uint8)
        
        return sampled_frames
