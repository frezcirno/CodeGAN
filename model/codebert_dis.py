from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch import Tensor

from .roberta import RobertaConfig, RobertaModel
import tokenizer


class CodeBertDiscriminator(nn.Module):
    """
    Cross-Encoder Discriminator powered by CodeBERT (RoBERTa).

    Packs each (source_code, comment) pair into a single joint sequence:
        [<s>, code_tokens..., </s>, comment_tokens..., </s>]
    removing internal padding tokens so every code token attends directly to
    every comment token across all Transformer layers. This solves both the
    capacity mismatch (strong G vs weak CNN D) and the lack of fine-grained
    cross-modal alignment.
    """

    def __init__(
        self,
        src_max_len: int = 256,
        tgt_max_len: int = 32,
        vocab_size: int = 50265,
        hidden_size: int = 768,
        drop_prob: float = 0.1,
        encoder_config: Optional[RobertaConfig] = None,
        max_joint_len: int = 300,
    ):
        super().__init__()
        if encoder_config is not None:
            self.encoder = RobertaModel(encoder_config)
            hidden_size = encoder_config.hidden_size
        else:
            self.encoder = RobertaModel.from_pretrained("microsoft/codebert-base")
            hidden_size = self.encoder.config.hidden_size

        self.src_max_len = src_max_len
        self.tgt_max_len = tgt_max_len
        self.max_joint_len = min(max_joint_len, self.encoder.config.max_position_embeddings - 2)

        self.head = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(drop_prob),
            nn.Linear(hidden_size, 1),
        )

    @property
    def embedding(self):
        return self.encoder.get_input_embeddings()

    def _pack_pair(self, source_ids: Tensor, target_ids: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Pack padded (source_ids, target_ids) into joint RoBERTa sequences:
            [bos, src_body..., eos, tgt_body..., eos, pad...]
        """
        batch_size = source_ids.size(0)
        device = source_ids.device
        bos_id = tokenizer.bos_token_id
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        packed_list = []
        max_len = 0

        for i in range(batch_size):
            src = source_ids[i]
            tgt = target_ids[i]

            src_valid = src[(src != pad_id) & (src != bos_id) & (src != eos_id)]
            tgt_valid = tgt[(tgt != pad_id) & (tgt != bos_id) & (tgt != eos_id)]

            # Reserve 3 special tokens: [bos] ... [eos] ... [eos]
            max_tgt = min(tgt_valid.numel(), self.tgt_max_len)
            max_src = max(1, self.max_joint_len - 3 - max_tgt)
            src_valid = src_valid[:max_src]
            tgt_valid = tgt_valid[:max_tgt]

            seq = torch.cat([
                torch.tensor([bos_id], dtype=torch.long, device=device),
                src_valid.long(),
                torch.tensor([eos_id], dtype=torch.long, device=device),
                tgt_valid.long(),
                torch.tensor([eos_id], dtype=torch.long, device=device),
            ], dim=0)
            packed_list.append(seq)
            if seq.numel() > max_len:
                max_len = seq.numel()

        joint_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=device)
        joint_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)

        for i, seq in enumerate(packed_list):
            length = seq.numel()
            joint_ids[i, :length] = seq
            joint_mask[i, :length] = 1

        return joint_ids, joint_mask

    def forward_logits(self, source_ids: Tensor, target_ids: Tensor) -> Tensor:
        """Return unnormalized logits of shape [batch_size]."""
        joint_ids, joint_mask = self._pack_pair(source_ids, target_ids)
        sequence_output = self.encoder(joint_ids, attention_mask=joint_mask)  # [B, L, H]
        cls_repr = sequence_output[:, 0, :]
        return self.head(cls_repr).squeeze(-1)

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
