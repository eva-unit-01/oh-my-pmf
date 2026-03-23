import os
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from transformers import HfArgumentParser, Trainer, TrainingArguments

from my_utils.dataset.dataset import NonOverhangDataset_selection

from utils.parser_arguments import ModelArguments, DataArguments
from utils.data_collator import my_collate_fn
from pmf import pmf


def parse_args():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    return model_args, data_args, training_args

def main():
    model_args, data_args, training_args = parse_args()
    os.makedirs(training_args.output_dir, exist_ok=True)
    
    prop_list = data_args.prop_list if data_args.prop_list else None

    train_base = NonOverhangDataset_selection(data_args.dataset_path, mode="train", prop_list=prop_list)
    val_base = NonOverhangDataset_selection(data_args.dataset_path, mode="val", prop_list=prop_list)

    prop_list = data_args.prop_list if data_args.prop_list else train_base.prop_list
    label_dim = len(prop_list)

    norm_mean = train_base.mean
    norm_std = train_base.std

    pixel_mean_flow = pmf(
        width=data_args.width,
        height=data_args.height,
        channels=data_args.channels,
        d_model=model_args.d_model,
        n_layers=model_args.n_layers,
        n_heads=model_args.n_heads,
        label_dim=label_dim,
        dropout=model_args.dropout,
        patch_size = model_args.patch_size,
        norm_mean=norm_mean,
        norm_std=norm_std
    )

    trainer = Trainer(
        model = pixel_mean_flow,
        args = training_args,
        train_dataset = train_base,
        eval_dataset = val_base,
        data_collator=my_collate_fn
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)

if __name__ == "__main__":
    main()




