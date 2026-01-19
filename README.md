# Wan Model

Wan模型是阿里巴巴开源的视频生成大模型，采用MoE（Mixture of Experts）架构，结合Transformer和扩散模型，支持文生视频、图生视频等多种生成任务，并具备电影级美学控制能力。

## 技术栈

* **深度学习框架**：PyTorch
* **模型架构**：Transformer + MoE + 扩散模型
* **分布式训练**：DeepSpeed 或 FSDP
* **视频处理**：OpenCV、FFmpeg
* **文本处理**：Hugging Face Transformers

## 项目结构

```
wan/
├── src/                # 源代码
├── configs/            # 配置文件
├── scripts/            # 脚本文件
├── requirements.txt    # 依赖项
└── README.md           # 项目说明
```

## 功能特性

* 支持文生视频（Text-to-Video）
* 支持图生视频（Image-to-Video）
* 支持电影级美学控制
* 采用MoE架构，高效利用计算资源
* 支持分布式训练

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练模型

```bash
python scripts/train.py --config configs/wan2.2.yaml
```

## 生成视频

```bash
python scripts/generate.py --model_path <model_path> --prompt <prompt>
```

## 许可证

Apache 2.0
