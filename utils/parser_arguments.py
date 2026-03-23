from dataclasses import dataclass, field

@dataclass
class ModelArguments:
    """
    
    """
    d_model: int = field(default=512, metadata={"help": "Dimension of the model"})
    n_layers: int = field(default=6, metadata={"help": "Number of layers in the model"})
    n_heads: int = field(default=8, metadata={"help": "Number of attention heads in the model"})
    dropout: float = field (default=0.3, metadata={"help": "Dropout rate"})
    patch_size: int = field(default=16, metadata={"help": "Size of the patches for the model"})

@dataclass
class DataArguments:
    """
    
    """
    width: int = field(default=128, metadata={"help": "Width of the input data"})
    height: int = field(default=128, metadata={"help": "Height of the input data"})
    channels: int = field(default=3, metadata={"help": "Number of channels in the input data"})
    prop_list: list[str] = field(default =None, metadata={"help": "List of properties to predict"})
    dataset_path: str = field(default="/data/hjy/datasets/better_dataset4", metadata={"help": "Path to the dataset"})


