import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import List, Dict, Any

class VideoDataset(Dataset):
    """
    视频数据集，用于加载视频和对应的文本描述
    """
    def __init__(self, 
                 data_dir: str, 
                 split: str = "train", 
                 spatial_size: tuple = (64, 64), 
                 temporal_size: int = 16, 
                 frame_step: int = 2, 
                 transform=None):
        """
        Args:
            data_dir: 数据目录，包含视频文件和对应的文本描述
            split: 数据集分割，可选值为 "train", "val", "test"
            spatial_size: 视频帧的空间尺寸 (height, width)
            temporal_size: 视频的时间尺寸（帧数）
            frame_step: 帧采样步长
            transform: 数据变换函数
        """
        self.data_dir = data_dir
        self.split = split
        self.spatial_size = spatial_size
        self.temporal_size = temporal_size
        self.frame_step = frame_step
        self.transform = transform
        
        # 加载数据列表
        self.data_list = self._load_data_list()
    
    def _load_data_list(self) -> List[Dict[str, str]]:
        """
        加载数据列表，每个元素包含视频路径和对应的文本描述
        """
        data_list = []
        split_dir = os.path.join(self.data_dir, self.split)
        
        # 遍历所有视频文件
        for root, dirs, files in os.walk(split_dir):
            for file in files:
                if file.endswith(".mp4") or file.endswith(".avi"):
                    video_path = os.path.join(root, file)
                    text_path = video_path.replace(".mp4", ".txt").replace(".avi", ".txt")
                    
                    # 检查文本文件是否存在
                    if os.path.exists(text_path):
                        with open(text_path, "r", encoding="utf-8") as f:
                            text = f.read().strip()
                        
                        data_list.append({
                            "video_path": video_path,
                            "text": text
                        })
        
        return data_list
    
    def _load_video(self, video_path: str) -> np.ndarray:
        """
        加载视频并进行采样
        Args:
            video_path: 视频路径
        Returns:
            video: 采样后的视频，形状为 (temporal_size, height, width, channels)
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
                # 调整大小
                frame = cv2.resize(frame, (self.spatial_size[1], self.spatial_size[0]))
                # 转换颜色空间，从BGR到RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        
        cap.release()
        
        # 转换为numpy数组
        video = np.array(frames, dtype=np.float32)
        
        return video
    
    def __len__(self) -> int:
        """
        返回数据集大小
        """
        return len(self.data_list)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        获取数据项
        Args:
            idx: 数据索引
        Returns:
            data: 包含视频和文本的数据字典
        """
        data_item = self.data_list[idx]
        video_path = data_item["video_path"]
        text = data_item["text"]
        
        # 加载视频
        video = self._load_video(video_path)
        
        # 数据变换
        if self.transform is not None:
            video = self.transform(video)
        
        # 转换为张量并调整形状
        # 从 (temporal_size, height, width, channels) 转换为 (channels, temporal_size, height, width)
        video = torch.from_numpy(video).permute(3, 0, 1, 2)
        
        return {
            "video": video,
            "text": text
        }

class ImageToVideoDataset(Dataset):
    """
    图像到视频数据集，用于加载图像和对应的视频
    """
    def __init__(self, 
                 data_dir: str, 
                 split: str = "train", 
                 spatial_size: tuple = (64, 64), 
                 temporal_size: int = 16, 
                 frame_step: int = 2, 
                 transform=None):
        """
        Args:
            data_dir: 数据目录，包含图像文件和对应的视频
            split: 数据集分割，可选值为 "train", "val", "test"
            spatial_size: 视频帧和图像的空间尺寸 (height, width)
            temporal_size: 视频的时间尺寸（帧数）
            frame_step: 帧采样步长
            transform: 数据变换函数
        """
        self.data_dir = data_dir
        self.split = split
        self.spatial_size = spatial_size
        self.temporal_size = temporal_size
        self.frame_step = frame_step
        self.transform = transform
        
        # 加载数据列表
        self.data_list = self._load_data_list()
    
    def _load_data_list(self) -> List[Dict[str, str]]:
        """
        加载数据列表，每个元素包含图像路径和对应的视频路径
        """
        data_list = []
        split_dir = os.path.join(self.data_dir, self.split)
        
        # 遍历所有图像文件
        for root, dirs, files in os.walk(split_dir):
            for file in files:
                if file.endswith(".jpg") or file.endswith(".png"):
                    image_path = os.path.join(root, file)
                    video_path = image_path.replace(".jpg", ".mp4").replace(".png", ".mp4")
                    
                    # 检查视频文件是否存在
                    if os.path.exists(video_path):
                        data_list.append({
                            "image_path": image_path,
                            "video_path": video_path
                        })
        
        return data_list
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """
        加载图像
        Args:
            image_path: 图像路径
        Returns:
            image: 加载的图像，形状为 (height, width, channels)
        """
        image = cv2.imread(image_path)
        # 调整大小
        image = cv2.resize(image, (self.spatial_size[1], self.spatial_size[0]))
        # 转换颜色空间，从BGR到RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32)
        
        return image
    
    def _load_video(self, video_path: str) -> np.ndarray:
        """
        加载视频并进行采样
        Args:
            video_path: 视频路径
        Returns:
            video: 采样后的视频，形状为 (temporal_size, height, width, channels)
        """
        # 重用VideoDataset中的视频加载逻辑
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
                # 调整大小
                frame = cv2.resize(frame, (self.spatial_size[1], self.spatial_size[0]))
                # 转换颜色空间，从BGR到RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        
        cap.release()
        
        # 转换为numpy数组
        video = np.array(frames, dtype=np.float32)
        
        return video
    
    def __len__(self) -> int:
        """
        返回数据集大小
        """
        return len(self.data_list)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        获取数据项
        Args:
            idx: 数据索引
        Returns:
            data: 包含图像和视频的数据字典
        """
        data_item = self.data_list[idx]
        image_path = data_item["image_path"]
        video_path = data_item["video_path"]
        
        # 加载图像和视频
        image = self._load_image(image_path)
        video = self._load_video(video_path)
        
        # 数据变换
        if self.transform is not None:
            image = self.transform(image)
            video = self.transform(video)
        
        # 转换为张量
        # 图像: (height, width, channels) -> (channels, height, width)
        image = torch.from_numpy(image).permute(2, 0, 1)
        # 视频: (temporal_size, height, width, channels) -> (channels, temporal_size, height, width)
        video = torch.from_numpy(video).permute(3, 0, 1, 2)
        
        return {
            "image": image,
            "video": video
        }
