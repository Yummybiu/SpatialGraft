"""
Recorder de-risk test: verifies CrossAttnRecorder against a REAL diffusers
Attention module on CPU (no SD weights needed). Guarded — skips cleanly if
torch/diffusers aren't installed, so the suite stays portable.

What it guarantees (the properties that matter for pilot Lock-B):
  - records cross-attention probs of shape (B, heads, Q, K)
  - probs are a valid softmax over K
  - the module's forward output is UNCHANGED by recording (recording can never
    corrupt the denoising run)
  - the original processor is restored after detach()
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers.models.attention_processor import Attention  # noqa: E402
from src.sd_spatial_signal import CrossAttnRecorder  # noqa: E402


def _make_cross_attn():
    return Attention(query_dim=32, cross_attention_dim=16, heads=4, dim_head=8).eval()


class _FakeUNet:
    def __init__(self, attn):
        self._attn = attn

    def named_modules(self):
        yield ("down_blocks.0.attn2", self._attn)


def test_recorder_shape_and_softmax_and_noncorruption():
    torch.manual_seed(0)
    attn = _make_cross_attn()
    hidden = torch.randn(2, 9, 32)   # B=2, Q=9, query_dim=32
    ctx = torch.randn(2, 7, 16)      # B=2, K=7 tokens, ctx dim=16

    with torch.no_grad():
        out_ref = attn(hidden, encoder_hidden_states=ctx)

    rec = CrossAttnRecorder()
    rec.attach(_FakeUNet(attn))
    with torch.no_grad():
        out_rec = attn(hidden, encoder_hidden_states=ctx)
    rec.detach()

    assert len(rec.records) == 1
    lid, probs = rec.records[0]
    assert lid.endswith("attn2")
    assert tuple(probs.shape) == (2, 4, 9, 7)               # (B, heads, Q, K)
    assert torch.allclose(probs.sum(-1), torch.ones(2, 4, 9), atol=1e-4)  # softmax
    assert torch.allclose(out_ref, out_rec, atol=1e-5)       # forward unchanged


def test_recorder_restores_processor():
    attn = _make_cross_attn()
    orig_type = type(attn.get_processor()).__name__
    rec = CrossAttnRecorder()
    rec.attach(_FakeUNet(attn))
    rec.detach()
    assert type(attn.get_processor()).__name__ == orig_type


def test_recorder_ignores_self_attention():
    # self-attention call (encoder_hidden_states=None) must record nothing
    attn = Attention(query_dim=32, heads=4, dim_head=8).eval()
    rec = CrossAttnRecorder()

    class _FakeSelfUNet:
        def named_modules(self):
            # name without attn2 -> recorder shouldn't even wrap it
            yield ("down_blocks.0.attn1", attn)

    rec.attach(_FakeSelfUNet())
    with torch.no_grad():
        attn(torch.randn(1, 9, 32))
    rec.detach()
    assert len(rec.records) == 0
