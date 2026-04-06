
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2Model
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm
from timm.models.vision_transformer import PatchEmbed
import os, json

from models.embedding import ContinousLabelEmbedder, TimestepEmbedder, hidden2pixel_embedding, adaln_embedding

class backbone(torch.nn.Module):
    def __init__(
            self,
            width,
            height,
            channels,
            d_model,
            n_layers,
            n_heads,
            label_dim,
            norm_mean,
            norm_std,
            dropout=0.1,
            patch_size=16,
            ):
        super().__init__()
        self.width = width
        self.height = height
        self.channels = channels
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.patch_size = patch_size
        self.label_dim = label_dim

        _mean = norm_mean if norm_mean is not None else torch.zeros(label_dim)
        _std  = norm_std  if norm_std  is not None else torch.ones(label_dim)

        self.register_buffer("norm_mean", _mean)
        self.register_buffer("norm_std", _std)

        qwen_config = Qwen2Config(
            hidden_size = d_model,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            intermediate_size=4*d_model,
            attention_dropout=dropout,
            hidden_dropout=dropout
        )

        #qwen_config._attn_implementation = "sdpa"

        # 实例化 Qwen2Model 的旋转位置编码（RoPE）
        # 需要注意的是，虽然你把 qwen 用作视觉 backbone，并没有用到真正的 text tokens，
        # 但 Qwen2DecoderLayer 内部在自注意力 (self-attn) 阶段会强求传入位置编码 `position_embeddings`
        # 否则它会尝试 unpacking `None` 导致报错。
        self.rotary_emb = Qwen2Model(qwen_config).rotary_emb 


        self.decoder_layers = nn.ModuleList(
            [
                nn.Sequential(
                    Qwen2RMSNorm(self.d_model),
                    Qwen2DecoderLayer(qwen_config, layer_idx=i),
                    adaln_embedding(hidden_size = d_model )
                )
                for i in range(n_layers)
            ]
        )
        
        #self.layer_norm = Qwen2RMSNorm(self.d_model)

        self.r_embed = TimestepEmbedder(self.d_model)
        self.t_embed = TimestepEmbedder(self.d_model)
        self.cond_embed = ContinousLabelEmbedder(self.d_model, self.label_dim)

        self.z_embed = PatchEmbed( 
            img_size=(self.height, self.width),
            patch_size = self.patch_size,
            in_chans=self.channels,
            embed_dim=self.d_model
        )# b c h w -> b n_patches d_model, 其中n_patches = (h//patch_size) * (w//patch_size), d_model 是embedding的维度

        self.proj2pixel = hidden2pixel_embedding(
            d_model = self.d_model,
            patch_size = self.patch_size,
            channels = self.channels
        )

    def unpatchify(self, x):
        """
        x : b, t, patch_size**2*c 。 x是decoder输出的hidden space tensor(b , t, d_model) proj回像素空间之后的tensor(b, t, patch_size**2*c)
        imgs: B C H W
        """
        c = self.channels
        p = self.patch_size
        h = self.height // p
        w = self.width // p

        x = x.reshape(shape=(x.shape[0], h, w, p , p, c))
        # 修正: einops/einsum 在 PyTorch 中不支持在输出端写 (h p) 这种带括号的计算式
        # 而是应该先把对应维度的字母提出来，然后再用 shape 重新 reshape (或者 permute 后 reshape)
        # 把形状从 [b, h, w, p, q, c] 转为 [b, c, h, p, w, q]
        x = torch.einsum('bhwpqc -> b c h p w q', x)
        # 最后合并维度: h和p合并为 H，w和q合并为 W
        x = x.reshape(shape=(x.shape[0], c, h * p, w * p))
        return x 



    def normalize(self, raw_labels):
        return (raw_labels - self.norm_mean) / self.norm_std
    
    def forward(self, zt, r, t, cond):
        """
        zt: b, c, h, w 
        r: b, 1
        t: b, 1
        cond: b, d

        """
        cond_injection = self.normalize(cond) #[b,d]
        # 使用 self.training 来判断当前模型是否处于训练模式
        cond_emb = self.cond_embed(cond_injection, train=False) # [b, d_model]
        x_emb = self.z_embed(zt) #[b, n_patches, d_model]
        r_emb = self.r_embed(r) #[b, d_model]
        t_emb = self.t_embed(t) #[b, d_model]
        c = cond_emb + r_emb + t_emb


        # Qwen2 需要计算 RoPE 的位置编码。
        # 我们根据序列长度 (n_patches) 即时计算出当前层所需的 position_embeddings
        seq_length = x_emb.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=x_emb.device)
        position_ids = position_ids.unsqueeze(0).expand(x_emb.size(0), -1) 
        
        # 获取 position_embeddings，返回值为 Tuple(cos, sin)
        # 你的 x_emb 形状是 [b, seq_len, d_model]，符合 qwen 的预期
        position_embeddings = self.rotary_emb(x_emb, position_ids)

        for norm, decoder , adaln in self.decoder_layers:
            # 现在将正确生成的 position_embeddings 传给 Qwen2DecoderLayer
            x_emb = norm(x_emb)
            x_emb = decoder(
                x_emb, 
                encoder_hidden_states=None, 
                encoder_attention_mask=None,
                position_embeddings=position_embeddings
            )
            # Qwen2DecoderLayer 返回的是 tuple，第一项是 hidden_states
            x_emb = x_emb[0]
            x_emb = adaln(x_emb, c)

        pixel_states = self.proj2pixel(x_emb,c) #[b, n_patches, patch_size**2*c]

        return self.unpatchify(pixel_states)

    
    def save_metadata(self, path):
        metadata ={
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "norm_mean": self.norm_mean,
            "norm_std": self.norm_std,
        }

        metadata_path = os.path.join(path, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f)

