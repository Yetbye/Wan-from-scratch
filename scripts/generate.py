import os
import argparse
import torch
from src.models.wan import WanModel
from src.inference.pipeline import VideoGenerationPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Generate video with Wan model")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--dim", type=int, default=512, help="Model dimension")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--mlp_hidden_dim", type=int, default=2048, help="MLP hidden dimension")
    parser.add_argument("--num_transformer_layers", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--num_experts", type=int, default=8, help="Number of experts in MoE")
    parser.add_argument("--top_k", type=int, default=2, help="Top-K experts to use")
    parser.add_argument("--num_train_timesteps", type=int, default=1000, help="Number of training timesteps")
    parser.add_argument("--beta_schedule", type=str, choices=["linear", "cosine"], default="linear", help="Beta schedule")
    
    # 生成参数
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--spatial_size", type=int, nargs=2, default=(64, 64), help="Spatial size (height, width)")
    parser.add_argument("--temporal_size", type=int, default=16, help="Temporal size")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of inference steps")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second")
    
    # 生成模式
    parser.add_argument("--mode", type=str, choices=["text_to_video", "image_to_video", "text_and_image_to_video"], required=True, help="Generation mode")
    parser.add_argument("--prompt", type=str, help="Text prompt (required for text_to_video and text_and_image_to_video modes)")
    parser.add_argument("--image_path", type=str, help="Image path (required for image_to_video and text_and_image_to_video modes)")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 检查参数
    if args.mode in ["text_to_video", "text_and_image_to_video"] and args.prompt is None:
        raise ValueError("--prompt is required for text_to_video and text_and_image_to_video modes")
    
    if args.mode in ["image_to_video", "text_and_image_to_video"] and args.image_path is None:
        raise ValueError("--image_path is required for image_to_video and text_and_image_to_video modes")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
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
    
    # 加载模型权重
    checkpoint = torch.load(args.model_path, map_location=torch.device(args.device))
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    print(f"Loaded model from: {args.model_path}")
    
    # 创建视频生成流水线
    pipeline = VideoGenerationPipeline(model, device=args.device)
    
    # 生成视频
    if args.mode == "text_to_video":
        # 从文本生成视频
        videos = pipeline.generate_video_from_text(
            prompt=args.prompt,
            batch_size=args.batch_size,
            spatial_size=args.spatial_size,
            temporal_size=args.temporal_size,
            num_inference_steps=args.num_inference_steps
        )
        
        # 保存视频
        for i, video in enumerate(videos):
            output_path = os.path.join(args.output_dir, f"text_to_video_{i}.mp4")
            pipeline.save_video(video, output_path, fps=args.fps)
            print(f"Saved video to: {output_path}")
    
    elif args.mode == "image_to_video":
        # 从图像生成视频
        videos = pipeline.generate_video_from_image(
            image_path=args.image_path,
            batch_size=args.batch_size,
            spatial_size=args.spatial_size,
            temporal_size=args.temporal_size,
            num_inference_steps=args.num_inference_steps
        )
        
        # 保存视频
        for i, video in enumerate(videos):
            output_path = os.path.join(args.output_dir, f"image_to_video_{i}.mp4")
            pipeline.save_video(video, output_path, fps=args.fps)
            print(f"Saved video to: {output_path}")
    
    elif args.mode == "text_and_image_to_video":
        # 从文本和图像生成视频
        videos = pipeline.generate_video_from_text_and_image(
            prompt=args.prompt,
            image_path=args.image_path,
            batch_size=args.batch_size,
            spatial_size=args.spatial_size,
            temporal_size=args.temporal_size,
            num_inference_steps=args.num_inference_steps
        )
        
        # 保存视频
        for i, video in enumerate(videos):
            output_path = os.path.join(args.output_dir, f"text_and_image_to_video_{i}.mp4")
            pipeline.save_video(video, output_path, fps=args.fps)
            print(f"Saved video to: {output_path}")


if __name__ == "__main__":
    main()
