import os
import argparse
import torch
from src.models.wan import WanModel
from src.data.datasets import VideoDataset, ImageToVideoDataset
from src.data.transforms import get_video_transforms, get_image_transforms
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train Wan model")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, required=True, help="Data directory")
    parser.add_argument("--dataset_type", type=str, choices=["text_to_video", "image_to_video"], default="text_to_video", help="Dataset type")
    parser.add_argument("--split", type=str, default="train", help="Dataset split")
    parser.add_argument("--val_split", type=str, default="val", help="Validation split")
    parser.add_argument("--spatial_size", type=int, nargs=2, default=(64, 64), help="Spatial size (height, width)")
    parser.add_argument("--temporal_size", type=int, default=16, help="Temporal size")
    parser.add_argument("--frame_step", type=int, default=2, help="Frame step")
    
    # 模型参数
    parser.add_argument("--dim", type=int, default=512, help="Model dimension")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--mlp_hidden_dim", type=int, default=2048, help="MLP hidden dimension")
    parser.add_argument("--num_transformer_layers", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--num_experts", type=int, default=8, help="Number of experts in MoE")
    parser.add_argument("--top_k", type=int, default=2, help="Top-K experts to use")
    parser.add_argument("--num_train_timesteps", type=int, default=1000, help="Number of training timesteps")
    parser.add_argument("--beta_schedule", type=str, choices=["linear", "cosine"], default="linear", help="Beta schedule")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--num_epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--log_dir", type=str, default="logs", help="Directory to save logs")
    parser.add_argument("--use_wandb", action="store_true", help="Use Weights & Biases for logging")
    parser.add_argument("--project_name", type=str, default="wan-model", help="Wandb project name")
    
    # 恢复训练
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint to resume training from")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 创建数据变换
    if args.dataset_type == "text_to_video":
        # 文本到视频任务
        train_transform = get_video_transforms(
            spatial_size=args.spatial_size,
            normalize=True,
            is_train=True
        )
        val_transform = get_video_transforms(
            spatial_size=args.spatial_size,
            normalize=True,
            is_train=False
        )
        
        # 创建数据集
        train_dataset = VideoDataset(
            data_dir=args.data_dir,
            split=args.split,
            spatial_size=args.spatial_size,
            temporal_size=args.temporal_size,
            frame_step=args.frame_step,
            transform=train_transform
        )
        
        val_dataset = VideoDataset(
            data_dir=args.data_dir,
            split=args.val_split,
            spatial_size=args.spatial_size,
            temporal_size=args.temporal_size,
            frame_step=args.frame_step,
            transform=val_transform
        )
    else:
        # 图像到视频任务
        train_transform = get_video_transforms(
            spatial_size=args.spatial_size,
            normalize=True,
            is_train=True
        )
        val_transform = get_video_transforms(
            spatial_size=args.spatial_size,
            normalize=True,
            is_train=False
        )
        
        # 创建数据集
        train_dataset = ImageToVideoDataset(
            data_dir=args.data_dir,
            split=args.split,
            spatial_size=args.spatial_size,
            temporal_size=args.temporal_size,
            frame_step=args.frame_step,
            transform=train_transform
        )
        
        val_dataset = ImageToVideoDataset(
            data_dir=args.data_dir,
            split=args.val_split,
            spatial_size=args.spatial_size,
            temporal_size=args.temporal_size,
            frame_step=args.frame_step,
            transform=val_transform
        )
    
    # 创建模型
    model = WanModel(
        dim=args.dim,
        num_heads=args.num_heads,
        mlp_hidden_dim=args.mlp_hidden_dim,
        num_transformer_layers=args.num_transformer_layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule=args.beta_schedule
    )
    
    # 恢复训练
    if args.resume_from_checkpoint is not None:
        checkpoint = torch.load(args.resume_from_checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Resumed from checkpoint: {args.resume_from_checkpoint}")
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.save_dir,
        log_dir=args.log_dir,
        use_wandb=args.use_wandb,
        project_name=args.project_name
    )
    
    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
