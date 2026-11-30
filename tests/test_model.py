"""build_tokenizer refuses a checkpoint that ships no chat template."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from cyberft import model as model_mod
from cyberft.config import load_config

REPO = Path(__file__).resolve().parents[1]
TINY = REPO / "configs" / "qlora-tiny.yaml"


class _NoTemplate:
    chat_template = None
    pad_token = None
    eos_token = "<eos>"


def test_build_tokenizer_requires_a_template(monkeypatch):
    cfg = load_config(TINY)
    monkeypatch.setattr(model_mod.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: _NoTemplate())
    with pytest.raises(RuntimeError, match="no chat template"):
        model_mod.build_tokenizer(cfg)
