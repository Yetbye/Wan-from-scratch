# Wan - 重构项目

基于Wan2.1的核心思想，使用基本库实现的视频生成模型。

## 项目概述

本项目是对Wan视频生成模型的重构，旨在：
- 学习Wan的核心技术原理
- 创建一个简洁、易于理解和扩展的代码库
- 支持基本的Text-to-Video和Image-to-Video功能
- 使用简化的架构，仅依赖基本库

## 项目结构

```
wan/
├── wan/
│   ├── __init__.py
│   ├── models/
│   │   ├── vae.py         # 视频VAE实现
│   │   └── diffusion.py   # 扩散模型核心实现
│   ├── inference/
│   │   ├── text2video.py  # Text-to-Video功能
│   │   └── image2video.py # Image-to-Video功能
│   ├── utils/
│   │   └── video_utils.py # 工具函数
│   └── examples/
│       ├── test_vae.py         # VAE测试脚本
│       ├── test_diffusion.py   # 扩散模型测试脚本
│       ├── test_text2video.py  # Text-to-Video测试脚本
│       ├── test_image2video.py # Image-to-Video测试脚本
│       └── test_utils.py       # 工具函数测试脚本
├── requirements.txt
└── README.md
```

## 安装

1. 克隆项目：
   ```bash
   git clone <repository-url>
   cd wan
   ```

2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

## 使用示例

### Text-to-Video

```python
from wan.inference.text2video import TextToVideo
import torch

# 创建模型
t2v = TextToVideo()

# 准备文本输入（实际应用中需要使用真实的文本编码）
text_input = torch.randint(0, 10000, (1, 10))

# 生成视频
with torch.no_grad():
    video = t2v.generate(text_input, num_steps=50)

print(f"生成的视频形状: {video.shape}")
```

### Image-to-Video

```python
from wan.inference.image2video import ImageToVideo
from wan.utils.video_utils import load_image
import torch

# 创建模型
i2v = ImageToVideo()

# 加载图像
image = load_image("path/to/image.jpg")
image = image.unsqueeze(0)  # 添加batch维度

# 生成视频
with torch.no_grad():
    video = i2v.generate(image, num_steps=50)

print(f"生成的视频形状: {video.shape}")
```

## 核心组件

### 视频VAE
- 用于视频的编码和解码
- 使用3D卷积网络处理视频的时间维度
- 支持从视频到潜在空间的映射

### 扩散模型
- 实现前向扩散和反向采样过程
- 使用余弦调度的beta值
- 支持从噪声生成视频

### 文本编码器
- 将文本描述编码为潜在空间向量
- 使用LSTM进行序列建模

### 图像编码器
- 将输入图像编码为潜在空间向量
- 使用2D卷积网络提取特征

## 注意事项

- 本项目是一个简化的实现，主要用于学习目的
- 生成的视频质量可能不如官方Wan模型
- 建议在至少8GB VRAM的GPU上运行

## 许可证

Apache 2.0
