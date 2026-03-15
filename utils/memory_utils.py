import torch
import gc

class MemoryOptimizer:
    """
    内存优化器
    提供内存使用的优化技术
    """
    
    @staticmethod
    def clear_cache():
        """
        清除PyTorch缓存
        """
        torch.cuda.empty_cache()
        gc.collect()
    
    @staticmethod
    def use_half_precision(model):
        """
        使用半精度浮点数
        
        Args:
            model: 要转换的模型
            
        Returns:
            转换后的模型
        """
        return model.half()
    
    @staticmethod
    def gradient_checkpointing(model, enable=True):
        """
        启用或禁用梯度检查点
        
        Args:
            model: 要处理的模型
            enable: 是否启用梯度检查点
        """
        for module in model.modules():
            if hasattr(module, 'gradient_checkpointing_enable'):
                if enable:
                    module.gradient_checkpointing_enable()
                else:
                    module.gradient_checkpointing_disable()
    
    @staticmethod
    def calculate_memory_usage():
        """
        计算当前GPU内存使用情况
        
        Returns:
            used: 已使用内存（MB）
            total: 总内存（MB）
        """
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1024 / 1024
            total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
            return used, total
        else:
            return 0, 0
    
    @staticmethod
    def print_memory_usage():
        """
        打印当前GPU内存使用情况
        """
        if torch.cuda.is_available():
            used, total = MemoryOptimizer.calculate_memory_usage()
            print(f"GPU内存使用: {used:.2f} MB / {total:.2f} MB ({used/total*100:.1f}%)")
        else:
            print("没有可用的GPU")

def reduce_video_resolution(video, target_resolution):
    """
    降低视频分辨率以减少内存使用
    
    Args:
        video: 视频张量，形状为 [batch_size, channels, time, height, width]
        target_resolution: 目标分辨率 (height, width)
        
    Returns:
        降低分辨率后的视频
    """
    import torch.nn.functional as F
    return F.interpolate(video, size=target_resolution, mode='bilinear', align_corners=False)

def reduce_video_frames(video, target_frames):
    """
    减少视频帧数以减少内存使用
    
    Args:
        video: 视频张量，形状为 [batch_size, channels, time, height, width]
        target_frames: 目标帧数
        
    Returns:
        减少帧数后的视频
    """
    if video.shape[2] <= target_frames:
        return video
    
    # 均匀采样帧
    indices = torch.linspace(0, video.shape[2]-1, target_frames, dtype=torch.long)
    return video[:, :, indices, :, :]
