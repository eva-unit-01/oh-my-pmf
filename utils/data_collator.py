import torch

def my_collate_fn(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.stack([item[1] for item in batch], dim=0)
    # 注意：为了适配 HF Trainer，这里必须强制将键名命名为 'labels'
    return {'image': images, 'labels': labels}