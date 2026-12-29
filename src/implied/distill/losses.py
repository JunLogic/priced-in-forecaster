"""Losses and the value head (needs torch).

Soft-label readout: a value head on the last prompt token's hidden state. Choice and reasons are in
docs/build/DISTILL_PLAN.md section 3.2. The head is one linear layer, zero-initialised, added to ``logit(b)``:
``logit q = logit(b) + w . h + c``. At step 0 the model therefore predicts B exactly, and training learns the
deviation from B that the clues justify (the same object the shrink step later mixes back).

Loss of the soft label: ``-(y log q + (1 - y) log(1 - q))`` for the target ``y = target_p``. It equals
``KL(y || q) + H(y)``, so the gradient is that of the project's KL loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["ValueHead", "soft_label_loss", "soft_label_kl", "masked_answer_loss", "select_answer_positions"]


class ValueHead(torch.nn.Module):
    def __init__(self, hidden_size: int, anchor: bool = True):
        super().__init__()
        self.linear = torch.nn.Linear(hidden_size, 1)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)
        self.anchor = anchor

    def forward(self, h: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Logit of the predicted probability, shape (batch,). ``h``: (batch, hidden); ``b``: (batch,) in (0, 1)."""
        out = self.linear(h.float()).squeeze(-1)
        if self.anchor:
            b = b.float().clamp(1e-4, 1 - 1e-4)
            out = out + torch.log(b / (1 - b))
        return out


def soft_label_loss(logit_q: torch.Tensor, target_p: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of the cross-entropy between Bernoulli(target_p) and Bernoulli(sigmoid(logit_q))."""
    return F.binary_cross_entropy_with_logits(logit_q.float(), target_p.float().clamp(1e-3, 1 - 1e-3))


def soft_label_kl(logit_q: torch.Tensor, target_p: torch.Tensor) -> torch.Tensor:
    """The same loss minus the entropy of the target: ``KL(y || q)``, zero when q = y (what the project reports)."""
    y = target_p.float().clamp(1e-3, 1 - 1e-3)
    h = -(y * torch.log(y) + (1 - y) * torch.log(1 - y))
    return F.binary_cross_entropy_with_logits(logit_q.float(), y, reduction="none") - h


def select_answer_positions(hidden: torch.Tensor, labels: torch.Tensor):
    """The hidden states that predict an answer token and the tokens they predict.

    ``hidden``: (B, T, H); ``labels``: (B, T) with -100 everywhere except the answer tokens. Position t-1 predicts
    token t, so the states are ``hidden[:, :-1]`` and the targets ``labels[:, 1:]``. Returns (states (N, H), targets (N,)).
    Only these states go through the language-model head, so a 4k-token prompt never builds a (T, vocab) logit matrix."""
    shifted = labels[:, 1:]
    keep = shifted != -100
    return hidden[:, :-1][keep], shifted[keep]


def masked_answer_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean token cross-entropy over the answer tokens only. ``logits``: (N, V); ``targets``: (N,)."""
    if targets.numel() == 0:
        raise ValueError("a row with no answer tokens")
    return F.cross_entropy(logits.float(), targets)
