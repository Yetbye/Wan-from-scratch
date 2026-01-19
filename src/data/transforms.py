import numpy as np
import torchvision.transforms as transforms
from typing import List, Callable, Any

class VideoTransform:
    """
    视频变换类，用于对视频进行预处理
    """
    def __init__(self, 
                 normalize: bool = True, 
                 mean: List[float] = [0.5, 0.5, 0.5], 
                 std: List[float] = [0.5, 0.5, 0.5],
                 random_flip: bool = True,
                 random_crop: bool = True,
                 spatial_size: tuple = (64, 64)):
        """
        Args:
            normalize: 是否进行归一化
            mean: 归一化的均值
            std: 归一化的标准差
            random_flip: 是否进行随机翻转
            random_crop: 是否进行随机裁剪
            spatial_size: 空间尺寸 (height, width)
        """
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.random_flip = random_flip
        self.random_crop = random_crop
        self.spatial_size = spatial_size
    
    def __call__(self, video: np.ndarray) -> np.ndarray:
        """
        对视频进行变换
        Args:
            video: 输入视频，形状为 (temporal_size, height, width, channels)
        Returns:
            transformed_video: 变换后的视频，形状为 (temporal_size, height, width, channels)
        """
        transformed_video = video.copy()
        
        # 随机水平翻转
        if self.random_flip and np.random.random() > 0.5:
            transformed_video = np.flip(transformed_video, axis=2)
        
        # 随机裁剪
        if self.random_crop:
            h, w = transformed_video.shape[1:3]
            th, tw = self.spatial_size
            
            if h > th and w > tw:
                # 随机选择裁剪区域
                i = np.random.randint(0, h - th)
                j = np.random.randint(0, w - tw)
                transformed_video = transformed_video[:, i:i+th, j:j+tw, :]
        
        # 归一化
        if self.normalize:
            transformed_video = transformed_video / 255.0  # 转换到 [0, 1]
            transformed_video = (transformed_video - self.mean) / self.std
        
        return transformed_video

class ImageTransform:
    """
    图像变换类，用于对图像进行预处理
    """
    def __init__(self, 
                 normalize: bool = True, 
                 mean: List[float] = [0.5, 0.5, 0.5], 
                 std: List[float] = [0.5, 0.5, 0.5],
                 random_flip: bool = True,
                 random_crop: bool = True,
                 spatial_size: tuple = (64, 64)):
        """
        Args:
            normalize: 是否进行归一化
            mean: 归一化的均值
            std: 归一化的标准差
            random_flip: 是否进行随机翻转
            random_crop: 是否进行随机裁剪
            spatial_size: 空间尺寸 (height, width)
        """
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.random_flip = random_flip
        self.random_crop = random_crop
        self.spatial_size = spatial_size
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        对图像进行变换
        Args:
            image: 输入图像，形状为 (height, width, channels)
        Returns:
            transformed_image: 变换后的图像，形状为 (height, width, channels)
        """
        transformed_image = image.copy()
        
        # 随机水平翻转
        if self.random_flip and np.random.random() > 0.5:
            transformed_image = np.flip(transformed_image, axis=1)
        
        # 随机裁剪
        if self.random_crop:
            h, w = transformed_image.shape[:2]
            th, tw = self.spatial_size
            
            if h > th and w > tw:
                # 随机选择裁剪区域
                i = np.random.randint(0, h - th)
                j = np.random.randint(0, w - tw)
                transformed_image = transformed_image[i:i+th, j:j+tw, :]
        
        # 归一化
        if self.normalize:
            transformed_image = transformed_image / 255.0  # 转换到 [0, 1]
            transformed_image = (transformed_image - self.mean) / self.std
        
        return transformed_image

class Compose:
    """
    组合多个变换
    """
    def __init__(self, transforms: List[Callable]) -> None:
        """
        Args:
            transforms: 变换函数列表
        """
        self.transforms = transforms
    
    def __call__(self, x: Any) -> Any:
        """
        对输入应用所有变换
        Args:
            x: 输入数据
        Returns:
            transformed_x: 变换后的数据
        """
        for transform in self.transforms:
            x = transform(x)
        return x

# 常用变换组合
def get_video_transforms(
    spatial_size: tuple = (64, 64),
    normalize: bool = True,
    mean: List[float] = [0.5, 0.5, 0.5],
    std: List[float] = [0.5, 0.5, 0.5],
    is_train: bool = True
) -> Compose:
    """
    获取视频变换组合
    Args:
        spatial_size: 空间尺寸 (height, width)
        normalize: 是否进行归一化
        mean: 归一化的均值
        std: 归一化的标准差
        is_train: 是否为训练集
    Returns:
        transforms: 变换组合
    """
    transforms_list = []
    
    if is_train:
        transforms_list.append(VideoTransform(
            normalize=normalize,
            mean=mean,
            std=std,
            random_flip=True,
            random_crop=True,
            spatial_size=spatial_size
        ))
    else:
        transforms_list.append(VideoTransform(
            normalize=normalize,
            mean=mean,
            std=std,
            random_flip=False,
            random_crop=False,
            spatial_size=spatial_size
        ))
    
    return Compose(transforms_list)

def get_image_transforms(
    spatial_size: tuple = (64, 64),
    normalize: bool = True,
    mean: List[float] = [0.5, 0.5, 0.5],
    std: List[float] = [0.5, 0.5, 0.5],
    is_train: bool = True
) -> Compose:
    """
    获取图像变换组合
    Args:
        spatial_size: 空间尺寸 (height, width)
        normalize: 是否进行归一化
        mean: 归一化的均值
        std: 归一化的标准差
        is_train: 是否为训练集
    Returns:
        transforms: 变换组合
    """
    transforms_list = []
    
    if is_train:
        transforms_list.append(ImageTransform(
            normalize=normalize,
            mean=mean,
            std=std,
            random_flip=True,
            random_crop=True,
            spatial_size=spatial_size
        ))
    else:
        transforms_list.append(ImageTransform(
            normalize=normalize,
            mean=mean,
            std=std,
            random_flip=False,
            random_crop=False,
            spatial_size=spatial_size
        ))
    
    return Compose(transforms_list)
