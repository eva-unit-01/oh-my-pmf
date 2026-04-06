import torch
from torch.func import jvp
import torch.nn as nn


import torch.nn.functional as F
from models.backbone import backbone

class pmf(torch.nn.Module):
    def __init__(self, 
            width=128,
            height=128,
            channels=1,
            d_model=768,
            n_layers=6,
            n_heads=6,
            label_dim=6,
            norm_mean=None,
            norm_std=None,
            dropout=0.1,
            patch_size=16
            ):
        super().__init__()
        self.backbone = backbone(
            width=width,
            height=height,
            channels=channels,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            label_dim=label_dim,
            norm_mean=norm_mean,
            norm_std=norm_std,
            dropout=dropout,
            patch_size=patch_size
        )

    def sample_r_t(self, batch_size, device):
        r = torch.rand(batch_size, 1, device=device)
        t = torch.rand(batch_size, 1, device=device)
        #需要保证r 是r,t 中较小的，t是较大的
        r, t = torch.min(r, t), torch.max(r, t)
        return r, t
        
    def forward(self, image, labels=None, **kwargs):
        """
        为了适配 Hugging Face Trainer 必须实现 forward 方法。
        Trainer 根据 collator 会传入 image 和 labels。
        """
        if labels is not None:
            # 训练和验证时计算 loss 并返回 Tuple, 保证第一个元素是标量 loss
            loss = self.compute_loss(image, labels)
            return (loss,)
        
        # 如果是纯推理阶段, 可以按需求返回 sample 的结果
        return self.sample(cond=image)
    
    @torch.compiler.disable # 目前 jvp 在 torch.compile 中不兼容，暂时禁用编译以确保功能正常
    def compute_loss(self, x0, cond):
        """
        x0: b, c, h, w, ground truth image
        r: b, 1
        t: b, 1
        cond: b, d

        """
        r , t = self.sample_r_t(x0.size(0), x0.device) #[b,1]
        r = r.view(-1,1,1,1) #[b, 1, 1, 1] -1代表自动推断维度
        t = t.view(-1,1,1,1)

        u_fn = lambda z, r, t  : (z - self.backbone(z, r, t, cond)) / (torch.clamp(t, min=5e-2))
        e = torch.randn_like(x0, device=x0.device)
        zt = (1-t)* x0 + t*e 
        x0pred = self.backbone(zt, r, t, cond)
        vtgt= e - x0
        ## prepare the jvp function
        
        #vtheta = self.backbone(zt, r, t, cond)
        
        # PyTorch 的 Flash Attention 和 Memory Efficient Attention 后端暂不支持 jvp（前向自动微分）
        # 必须强制使用 Math 后端来执行 sdpa，否则会报错 NotImplementedError
        with torch.nn.attention.sdpa_kernel(backends=[torch.nn.attention.SDPBackend.MATH]):
            value, grad = jvp(u_fn, (zt,r,t), (vtgt,torch.zeros_like(r),torch.ones_like(t)))
        
        detached_grad = grad.detach()
        vpred = value + (t-r)*detached_grad
        
        return F.mse_loss(vpred, vtgt)




    @torch.no_grad()
    def sample(self, cond, cfg=2.0, steps = 1):

        """
        cond: b, d

        output: b, c, h, w
        
        """
        # time_steps = torch.linspace(0, 1, steps+1).unsqueeze(1).to(cond.device)
        # r = torch.zeros
        batch_size = cond.size(0)
        e = torch.randn(batch_size, self.backbone.channels, self.backbone.height, self.backbone.width, device=cond.device)
        r = torch.zeros(batch_size, 1, device=cond.device)
        t = torch.ones(batch_size, 1, device=cond.device)

        return self.backbone(e, r, t, cond)

