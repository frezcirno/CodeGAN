from typing import Optional
import torch
import torch.nn as nn
from torch import Tensor

from .modules import Conv2dHub
import tokenizer


class CrossModalCNNClassifier(nn.Module):
    """
    Upgraded CNN discriminator that fixes the lack of code-comment interaction
    in `cnn1.py`.

    Instead of passing `concat([src_feats, tgt_feats])` into a single linear
    layer (which decomposes into w1^T f(x) + w2^T g(y) with zero cross-modal
    interaction), this module computes heuristic matching features:
        [u, v, |u - v|, u * v]
    followed by a LayerNorm + GELU MLP head so the discriminator can judge
    semantic alignment between source code and generated comment.
    """

    def __init__(
        self,
        src_max_len: int,
        tgt_max_len: int,
        vocab_size: int,
        hidden_size: int = 768,
        drop_prob: float = 0.2,
        src_max_kernel_size: int = 16,
        tgt_max_kernel_size: int = 16,
        mlp_hidden_size: int = 512,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=tokenizer.pad_token_id)
        self.dropout = nn.Dropout(drop_prob)

        self.src_conv2d = Conv2dHub(src_max_kernel_size, src_max_len, hidden_size)
        self.tgt_conv2d = Conv2dHub(tgt_max_kernel_size, tgt_max_len, hidden_size)

        # Project both branches to a common semantic dimension so element-wise
        # interaction (|u - v|, u * v) works even if src/tgt kernel sets differ.
        self.src_proj = nn.Sequential(
            nn.Linear(self.src_conv2d.out_features, mlp_hidden_size),
            nn.LayerNorm(mlp_hidden_size),
            nn.GELU(),
        )
        self.tgt_proj = nn.Sequential(
            nn.Linear(self.tgt_conv2d.out_features, mlp_hidden_size),
            nn.LayerNorm(mlp_hidden_size),
            nn.GELU(),
        )

        # [u, v, |u - v|, u * v] -> 4 * mlp_hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(mlp_hidden_size * 4, mlp_hidden_size),
            nn.LayerNorm(mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(drop_prob),
            nn.Linear(mlp_hidden_size, 1),
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight.data)
            if module.bias is not None:
                nn.init.constant_(module.bias.data, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.uniform_(module.weight.data, -0.1, 0.1)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.Conv2d):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.kaiming_uniform_(param.data)
                elif 'bias' in name:
                    nn.init.constant_(param.data, 0)

    def init_embeddings_from_codebert(self, embedding_weight: Tensor, freeze: bool = False):
        """Initialize discriminator embeddings from a pretrained CodeBERT embedding matrix."""
        if embedding_weight.shape != self.embedding.weight.shape:
            raise ValueError(
                f"Shape mismatch: expected {self.embedding.weight.shape}, got {embedding_weight.shape}"
            )
        with torch.no_grad():
            self.embedding.weight.copy_(embedding_weight)
        self.embedding.weight.requires_grad = not freeze

    def forward_logits(self, source_ids: Tensor, target_ids: Tensor) -> Tensor:
        """Return unnormalized logits of shape [batch_size]."""
        x = self.dropout(self.embedding(source_ids)).unsqueeze(1)
        y = self.dropout(self.embedding(target_ids)).unsqueeze(1)

        u = self.src_proj(self.src_conv2d(x))
        v = self.tgt_proj(self.tgt_conv2d(y))

        fused = torch.cat([u, v, torch.abs(u - v), u * v], dim=1)
        return self.classifier(fused).squeeze(-1)

    def forward(self, source_ids: Tensor, target_ids: Tensor, return_logits: bool = False) -> Tensor:
        """
        Inputs:
            source_ids: [batch_size, src_max_len]
            target_ids: [batch_size, tgt_max_len]
        Outputs:
            scores: [batch_size] in (0, 1), or raw logits if return_logits=True
        """
        logits = self.forward_logits(source_ids, target_ids)
        return logits if return_logits else torch.sigmoid(logits)
