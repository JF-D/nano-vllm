import torch
from torch import nn
from dataclasses import dataclass
from nanovllm.utils.vllm_utils import USE_VLLM_OPS


@dataclass
class SamplerOutput:
    sampled_token_ids: torch.Tensor


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return SamplerOutput(sample_tokens.unsqueeze(-1)) if USE_VLLM_OPS else sample_tokens
