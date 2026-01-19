import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb
from typing import Dict, Any, Optional

class Trainer:
    """
    训练器类，负责模型的训练和验证
    """
    def __init__(self, 
                 model: nn.Module, 
                 train_dataset: Any, 
                 val_dataset: Optional[Any] = None,
                 batch_size: int = 8,
                 lr: float = 1e-4,
                 weight_decay: float = 0.01,
                 num_epochs: int = 100,
                 device: str = "cuda",
                 save_dir: str = "checkpoints",
                 log_dir: str = "logs",
                 use_wandb: bool = False,
                 project_name: str = "wan-model"):
        """
        Args:
            model: 要训练的模型
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            batch_size: 批量大小
            lr: 学习率
            weight_decay: 权重衰减
            num_epochs: 训练轮数
            device: 训练设备
            save_dir: 模型保存目录
            log_dir: 日志保存目录
            use_wandb: 是否使用WandB进行日志记录
            project_name: WandB项目名称
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.device = device
        self.save_dir = save_dir
        self.log_dir = log_dir
        self.use_wandb = use_wandb
        self.project_name = project_name
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )
        
        # 移动模型到设备
        self.model.to(self.device)
        
        # 定义优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        
        # 定义学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs
        )
        
        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 初始化WandB
        if self.use_wandb:
            wandb.init(project=self.project_name, config={
                "batch_size": self.batch_size,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "num_epochs": self.num_epochs,
            })
            wandb.watch(self.model)
    
    def train_one_epoch(self, epoch: int) -> float:
        """
        训练一个轮次
        Args:
            epoch: 当前轮次
        Returns:
            avg_train_loss: 平均训练损失
        """
        self.model.train()
        train_loss = 0.0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
        
        for batch in progress_bar:
            # 将数据移动到设备
            if "text" in batch:
                # 文本到视频任务
                video = batch["video"].to(self.device)
                text = batch["text"]
                
                # 计算损失
                loss = self.model.train_step(video, text=text)
            elif "image" in batch:
                # 图像到视频任务
                video = batch["video"].to(self.device)
                image = batch["image"].to(self.device)
                
                # 计算损失
                loss = self.model.train_step(video, images=image)
            else:
                raise ValueError("Batch must contain either 'text' or 'image' key")
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新参数
            self.optimizer.step()
            
            # 记录损失
            train_loss += loss.item()
            
            # 更新进度条
            progress_bar.set_postfix({"loss": loss.item()})
        
        # 更新学习率
        self.scheduler.step()
        
        # 计算平均损失
        avg_train_loss = train_loss / len(self.train_loader)
        
        return avg_train_loss
    
    def validate(self) -> float:
        """
        验证模型
        Returns:
            avg_val_loss: 平均验证损失
        """
        if self.val_dataset is None:
            raise ValueError("Validation dataset is not provided")
        
        self.model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # 将数据移动到设备
                if "text" in batch:
                    # 文本到视频任务
                    video = batch["video"].to(self.device)
                    text = batch["text"]
                    
                    # 计算损失
                    loss = self.model.train_step(video, text=text)
                elif "image" in batch:
                    # 图像到视频任务
                    video = batch["video"].to(self.device)
                    image = batch["image"].to(self.device)
                    
                    # 计算损失
                    loss = self.model.train_step(video, images=image)
                else:
                    raise ValueError("Batch must contain either 'text' or 'image' key")
                
                # 记录损失
                val_loss += loss.item()
        
        # 计算平均损失
        avg_val_loss = val_loss / len(self.val_loader)
        
        return avg_val_loss
    
    def save_model(self, epoch: int, train_loss: float, val_loss: Optional[float] = None):
        """
        保存模型
        Args:
            epoch: 当前轮次
            train_loss: 训练损失
            val_loss: 验证损失
        """
        # 构建模型文件名
        if val_loss is not None:
            model_filename = f"model_epoch_{epoch+1}_train_{train_loss:.4f}_val_{val_loss:.4f}.pt"
        else:
            model_filename = f"model_epoch_{epoch+1}_train_{train_loss:.4f}.pt"
        
        model_path = os.path.join(self.save_dir, model_filename)
        
        # 保存模型状态
        torch.save({
            "epoch": epoch+1,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss
        }, model_path)
        
        print(f"Model saved at: {model_path}")
    
    def train(self):
        """
        开始训练
        """
        best_val_loss = float("inf")
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            
            # 训练一个轮次
            train_loss = self.train_one_epoch(epoch)
            
            # 验证
            if self.val_dataset is not None:
                val_loss = self.validate()
                print(f"Validation Loss: {val_loss:.4f}")
                
                # 保存最佳模型
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_model(epoch, train_loss, val_loss)
                
                # 记录日志
                if self.use_wandb:
                    wandb.log({
                        "epoch": epoch+1,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "lr": self.optimizer.param_groups[0]["lr"]
                    })
            else:
                # 保存模型
                self.save_model(epoch, train_loss)
                
                # 记录日志
                if self.use_wandb:
                    wandb.log({
                        "epoch": epoch+1,
                        "train_loss": train_loss,
                        "lr": self.optimizer.param_groups[0]["lr"]
                    })
            
            print(f"Train Loss: {train_loss:.4f}")
        
        # 训练结束
        print("\nTraining completed!")
        
        # 关闭WandB
        if self.use_wandb:
            wandb.finish()
