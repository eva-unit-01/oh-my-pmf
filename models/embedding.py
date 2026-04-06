import torch
import torch.nn as nn
import math

## 来自DiT官方实现
# https://github.com/facebookresearch/DiT/blob/main/models.py

#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        """
        t: b, 1(原版代码默认接受[t,],我们进行了修改适配)
        output: b, hidden_size
        """
        t = t.reshape(-1)
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

## LabelEmbedder从离散改成了ContinousLabelEmbedder，主要是为了支持连续标签的输入。

class ContinousLabelEmbedder(nn.Module):
    """
    连续label embedder
    """
    def __init__(self, d_model, label_dim, dropout_prob = 0.1):
        super().__init__()
        self.d_model = d_model
        self.label_dim = label_dim
        self.dropout_prob = dropout_prob
        self.null_embedding = torch.zeros(d_model)  # 用于丢弃标签时的占位符
        self.embeddings = nn.Sequential(
            nn.Linear(label_dim, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True)
        )

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        
        # 使用 labels.dtype 确保 null_embedding 和 labels 数据类型一致 (支持 bf16/fp16/fp32)
        labels[drop_ids] = self.null_embedding.to(device=labels.device, dtype=labels.dtype)

        return labels

    def forward(self, labels, train, force_drop_ids=None):
        """
        labels :b label_dim
        output: b d_model
        """
        labels = self.embeddings(labels)
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        return labels



class hidden2pixel_embedding(nn.Module):
    #参考了DiT的final layer
    def __init__(self, d_model, patch_size, channels):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.channels = channels
        self.target_dim = patch_size**2 * channels

        self.adaln = adaln_embedding(hidden_size= d_model)
        self.proj2pixel = nn.Sequential(
            nn.Linear(d_model, self.target_dim, bias=True),
            nn.SiLU(),
            nn.Linear(self.target_dim, self.target_dim, bias=True)
        )

    def forward(self, x, c):
        """
        x: b t d_model
        c: b d_model
        output: b t patch_size**2 * c
        """
        x = self.adaln(x, c)
        x = self.proj2pixel(x)
        return x


class adaln_embedding(nn.Module):
    """
    Adaptive Layer Norm实现条件注入。

    """
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size * 2, bias = True)
        )
        self.layer_norm = nn.LayerNorm(self.hidden_size)

    def forward(self, x, c):
        """
        x b t d
        c b d 
        
        """
        #assert x.size(0) == c.size(0), "Batch size of x and c must be the same"
        assert c.size(1) == self.hidden_size, f"condition维数必须等于hidden_size，当前condition为{c.shape}，hidden_size为{self.hidden_size}"
        x = self.layer_norm(x)
        shift, scale = self.adaln(c).chunk(2, dim=-1)
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    