from typing import Optional
import torch.nn as nn

from .cnn import CNNClassifier as LegacyHighwayCNN
from .cnn1 import CNNClassifier as LegacyCNN1
from .cnn_cross import CrossModalCNNClassifier
from .codebert_dis import CodeBertDiscriminator
from .roberta import RobertaConfig


def build_discriminator(
    dis_type: str,
    src_max_len: int,
    tgt_max_len: int,
    vocab_size: int,
    hidden_size: int = 768,
    drop_prob: float = 0.2,
    encoder_config: Optional[RobertaConfig] = None,
) -> nn.Module:
    """Factory for discriminator architectures."""
    if dis_type == "cnn_cross":
        return CrossModalCNNClassifier(
            src_max_len=src_max_len,
            tgt_max_len=tgt_max_len,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            drop_prob=drop_prob,
        )
    if dis_type == "codebert":
        return CodeBertDiscriminator(
            src_max_len=src_max_len,
            tgt_max_len=tgt_max_len,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            drop_prob=drop_prob,
            encoder_config=encoder_config,
        )
    if dis_type == "cnn1":
        return LegacyCNN1(src_max_len, tgt_max_len, vocab_size, hidden_size)
    if dis_type == "cnn":
        return LegacyHighwayCNN(src_max_len, tgt_max_len, vocab_size, hidden_size)
    raise ValueError(f"Unknown dis_type: {dis_type!r}. Choose from 'cnn_cross', 'codebert', 'cnn1', 'cnn'.")
