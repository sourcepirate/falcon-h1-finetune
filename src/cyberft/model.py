"""Falcon-H1 QLoRA construction - one dtype decision, no runtime casting.

Two Falcon-H1 specifics live here and must not be removed:
  * ``llm_int8_skip_modules=["out_proj"]`` - the Mamba kernel consumes that weight
    directly and cannot take a 4-bit packed tensor (TII fine-tuning guide).
  * LoRA never targets ``out_proj`` / ``conv1d`` - they bypass the LoRA forward.
"""

from __future__ import annotations

import logging
import os
from typing import Any, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .config import Config
from .errors import DependencyError

log = logging.getLogger(__name__)


def resolve_device() -> torch.device:
    """Best device this machine actually has: cuda > mps > cpu.

    bitsandbytes 4-bit needs CUDA; MPS/CPU take the ``quant == "none"`` path.
    """
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(cfg: Config) -> torch.dtype:
    """bf16 where it is real, fp16 otherwise. ``including_emulation=False`` is what makes
    this safe on a T4, where ``is_bf16_supported()`` would otherwise return True.

    Off-CUDA (MPS/CPU) there is no AMP at all -- ``build_args`` fixes bf16=False,
    fp16=False -- so the whole model runs in one dtype: fp32. Training a frozen
    fp32 base keeps the Mamba reference kernels out of fp16, which is where the
    SSM state tends to underflow.
    """
    if cfg.model.dtype == "bf16":
        return torch.bfloat16
    if cfg.model.dtype == "fp16":
        return torch.float16
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def build_tokenizer(cfg: Config) -> PreTrainedTokenizerBase:
    """Load the checkpoint tokenizer and require a chat template.

    Every official Falcon-H1 instruct checkpoint ships ``chat_template.jinja``
    (transformers >= 4.45 loads it into ``tokenizer.chat_template``). There is
    deliberately no fallback: a substitute template trains the adapter on a
    format the base model was not trained on.
    """
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.id)
    if tokenizer.chat_template is None:
        raise RuntimeError(
            f"{cfg.model.id} ships no chat template; use an instruct checkpoint "
            "that includes chat_template.jinja, or set tokenizer.chat_template"
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_plain(cfg: Config, dtype: torch.dtype) -> PreTrainedModel:
    """Single-device load. ``device_map={"": 0}`` is a CUDA index, so on MPS/CPU
    the weights are moved explicitly instead of being dispatched by accelerate."""
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "attn_implementation": cfg.model.attn,
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(cfg.model.id, **kwargs)
    if "device_map" not in kwargs:
        # .to() moves params in place; cast because the Module.to overload
        # wrapper expects torch._C.device, which torch.device is not
        # assignable to in the installed stubs.
        cast(Any, model).to(resolve_device())
    return model


def _load_base(cfg: Config, dtype: torch.dtype) -> PreTrainedModel:
    if cfg.model.quant == "none":
        return _load_plain(cfg, dtype)
    if not torch.cuda.is_available():
        raise DependencyError(
            "model.quant=4bit needs bitsandbytes on CUDA; this machine has no GPU "
            "(set model.quant: none for plain LoRA on MPS/CPU)"
        )
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=list(cfg.model.bnb_skip_modules),
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.id,
        quantization_config=bnb,
        dtype=dtype,
        device_map={"": 0},
        attn_implementation=cfg.model.attn,
    )
    model.config.use_cache = False
    return model


def build_model(cfg: Config) -> PeftModel:
    """4-bit base + fresh LoRA adapters.

    The adapters are fp32: ``prepare_model_for_kbit_training`` upcasts the base
    to fp32 and PEFT creates LoRA weights to match, casting adapter inputs on
    the fly. This is the supported configuration, not a mismatch.
    """
    base = prepare_model_for_kbit_training(
        _load_base(cfg, amp_dtype(cfg)),
        use_gradient_checkpointing=cfg.train.gradient_checkpointing,
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=list(cfg.lora.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("trainable parameters: %s", f"{trainable:,}")
    return model


def attach_adapter(cfg: Config, adapter_dir: str | os.PathLike) -> PeftModel:
    """Trained adapter on a fresh base (quantized per model.quant), for evaluation and export."""
    base: PreTrainedModel
    base = _load_plain(cfg, amp_dtype(cfg)) if cfg.model.quant == "none" else _load_base(cfg, amp_dtype(cfg))
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    model.eval()
    return model
