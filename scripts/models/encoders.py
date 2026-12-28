"""
The one definition of the user tower. Training, evaluation and every diagnostic import it
from here.

It used to be copy-pasted into nine files, and the copies drifted: the eval versions
L2-normalized their output and the training version did not, so retraining from this repo
would have brought back the exploding-norm bug (docs/DETAILS.md, Engineering notes).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UserHistoryEncoder(nn.Module):
    """History embeddings -> multi-head self-attention -> masked mean -> linear -> unit norm."""

    def __init__(self, embedding_dim: int = 256, num_heads: int = 2):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads,
                                               batch_first=True)
        self.projection = nn.Linear(embedding_dim, embedding_dim)

    @staticmethod
    def masked_mean(seq: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        mask = history_mask.unsqueeze(-1).float()
        return (seq * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)

    def encode_unnormalized(self, history_embeddings: torch.Tensor, history_mask: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor]:
        """Output BEFORE the final normalize. Only for diagnosing norm growth."""
        attn_output, attn_weights = self.attention(
            query=history_embeddings, key=history_embeddings, value=history_embeddings,
            key_padding_mask=~history_mask.bool())
        return self.projection(self.masked_mean(attn_output, history_mask)), attn_weights

    def forward(self, history_embeddings: torch.Tensor, history_mask: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        user_embedding, attn_weights = self.encode_unnormalized(history_embeddings, history_mask)
        return F.normalize(user_embedding, p=2, dim=-1), attn_weights
