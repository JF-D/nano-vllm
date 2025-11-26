import os
import torch
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field

# Check environment variable
USE_VLLM_OPS = os.environ.get('MLP_SERVER_USE_VLLM_OPS', '0') == '1'

if USE_VLLM_OPS:
    try:
        # Sampler
        from vllm.v1.sample.sampler import Sampler as VllmSampler
        from vllm.v1.sample.metadata import SamplingMetadata as VllmSamplingMetadata
        from vllm.v1.sample.logits_processor import LogitsProcessors as VllmLogitsProcessors
        # LayerNorm
        from vllm.model_executor.layers.layernorm import rms_norm as vllm_rms_norm
        from vllm.model_executor.layers.layernorm import fused_add_rms_norm as vllm_fused_add_rms_norm
        # Activation & RoPE
        from vllm.model_executor.layers.activation import SiluAndMul as VllmSiluAndMul
        from vllm.model_executor.layers.rotary_embedding import get_rope as VllmGetRope

    except ImportError:
        print("Warning: MLP_SERVER_USE_VLLM_OPS=1 but vllm not found. Fallback to native ops.")
        USE_VLLM_OPS = False


@dataclass
class LogitsProcessors:
    pass


@dataclass
class SamplingMetadata:
    temperature: torch.Tensor
    all_greedy: bool = False
    all_random: bool = False
    top_p: Optional[torch.Tensor] = None
    top_k: Optional[torch.Tensor] = None
    generators: Dict[int, torch.Generator] = field(default_factory=dict)
    max_num_logprobs: Optional[int] = None
    no_penalties: bool = True
    prompt_token_ids: Optional[torch.Tensor] = None
    frequency_penalties: Optional[torch.Tensor] = None
    presence_penalties: Optional[torch.Tensor] = None
    repetition_penalties: Optional[torch.Tensor] = None
    output_token_ids: List[List[int]] = field(default_factory=list)
    bad_words_token_ids: Dict[int, List[int]] = field(default_factory=dict)
    logitsprocs: Optional[LogitsProcessors] = None
    allowed_token_ids_mask: Optional[torch.Tensor] = None


if USE_VLLM_OPS:
    SamplingMetadata = VllmSamplingMetadata
    LogitsProcessors = VllmLogitsProcessors
