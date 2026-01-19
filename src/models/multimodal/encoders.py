import torch
import torch.nn as nn
from transformers import CLIPTextModel, CLIPVisionModel, CLIPTokenizer, CLIPVisionModelWithProjection

class TextEncoder(nn.Module):
    """
    文本编码器，使用CLIP Text Encoder
    """
    def __init__(self, model_name="openai/clip-vit-base-patch32", max_length=77):
        super().__init__()
        self.model = CLIPTextModel.from_pretrained(model_name)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        self.dim = self.model.config.hidden_size
    
    def forward(self, text):
        """
        Args:
            text: 文本列表，形状为 (batch_size,)
        Returns:
            text_embeddings: 文本嵌入，形状为 (batch_size, seq_len, dim)
            pooled_text_embeddings: 池化后的文本嵌入，形状为 (batch_size, dim)
        """
        # 对文本进行编码
        inputs = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.model.device)
        
        # 获取文本嵌入
        outputs = self.model(**inputs)
        text_embeddings = outputs.last_hidden_state
        pooled_text_embeddings = outputs.pooler_output
        
        return text_embeddings, pooled_text_embeddings

class ImageEncoder(nn.Module):
    """
    图像编码器，使用CLIP Vision Encoder
    """
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        super().__init__()
        self.model = CLIPVisionModel.from_pretrained(model_name)
        self.dim = self.model.config.hidden_size
    
    def forward(self, images):
        """
        Args:
            images: 图像张量，形状为 (batch_size, channels, height, width)
        Returns:
            image_embeddings: 图像嵌入，形状为 (batch_size, seq_len, dim)
            pooled_image_embeddings: 池化后的图像嵌入，形状为 (batch_size, dim)
        """
        # 获取图像嵌入
        outputs = self.model(images)
        image_embeddings = outputs.last_hidden_state
        pooled_image_embeddings = outputs.pooler_output
        
        return image_embeddings, pooled_image_embeddings

class MultiModalEncoder(nn.Module):
    """
    多模态编码器，整合文本和图像编码器
    """
    def __init__(self, text_model_name="openai/clip-vit-base-patch32", image_model_name="openai/clip-vit-base-patch32"):
        super().__init__()
        self.text_encoder = TextEncoder(text_model_name)
        self.image_encoder = ImageEncoder(image_model_name)
        
        # 确保文本和图像编码器的输出维度相同
        assert self.text_encoder.dim == self.image_encoder.dim, "Text and image encoder dimensions must match"
        self.dim = self.text_encoder.dim
        
        # 条件投影层，将多模态嵌入投影到扩散模型的条件维度
        self.condition_proj = nn.Linear(self.dim, self.dim)
    
    def forward(self, text=None, images=None):
        """
        Args:
            text: 文本列表，形状为 (batch_size,)
            images: 图像张量，形状为 (batch_size, channels, height, width)
        Returns:
            condition_embeddings: 条件嵌入，形状为 (batch_size, dim)
        """
        if text is not None and images is not None:
            # 同时使用文本和图像作为条件
            _, pooled_text_embeddings = self.text_encoder(text)
            _, pooled_image_embeddings = self.image_encoder(images)
            condition_embeddings = (pooled_text_embeddings + pooled_image_embeddings) / 2
        elif text is not None:
            # 仅使用文本作为条件
            _, pooled_text_embeddings = self.text_encoder(text)
            condition_embeddings = pooled_text_embeddings
        elif images is not None:
            # 仅使用图像作为条件
            _, pooled_image_embeddings = self.image_encoder(images)
            condition_embeddings = pooled_image_embeddings
        else:
            raise ValueError("At least one of text or images must be provided")
        
        # 投影条件嵌入
        condition_embeddings = self.condition_proj(condition_embeddings)
        
        return condition_embeddings
