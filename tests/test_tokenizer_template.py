"""Every official Falcon-H1 instruct checkpoint must ship a chat template.

Network-gated: set ``CYBERFT_NETWORK_TESTS=1`` to run. The default CI job stays
offline, so this is an explicit pre-release check rather than a per-PR gate.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("transformers")

MODEL_IDS = (
    "tiiuae/Falcon-H1-3B-Instruct",
    "tiiuae/Falcon-H1-0.5B-Instruct",
)

pytestmark = pytest.mark.skipif(
    os.environ.get("CYBERFT_NETWORK_TESTS") != "1",
    reason="set CYBERFT_NETWORK_TESTS=1 to hit the Hugging Face Hub",
)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_checkpoint_ships_chat_template(model_id: str) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    assert tokenizer.chat_template
