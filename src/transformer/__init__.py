"""A clean, from-scratch PyTorch implementation of the Transformer.

Reference: Vaswani et al., *Attention Is All You Need* (2017).
https://arxiv.org/abs/1706.03762
"""

from .config import Config, DataConfig, InferenceConfig, ModelConfig, TrainingConfig
from .model import (
    Decoder,
    DecoderLayer,
    Encoder,
    EncoderLayer,
    MultiHeadAttention,
    PositionalEncoding,
    PositionWiseFeedForward,
    Transformer,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Transformer",
    "Encoder",
    "Decoder",
    "EncoderLayer",
    "DecoderLayer",
    "MultiHeadAttention",
    "PositionWiseFeedForward",
    "PositionalEncoding",
    "Config",
    "ModelConfig",
    "DataConfig",
    "TrainingConfig",
    "InferenceConfig",
]
