"""Shape + parameter-budget tests for the two brains."""
import torch

from topspinlm.agents import TopspinNano, TopspinLM, count_params
from topspinlm.court import OBS_DIM, N_ACTIONS

BUDGET = 10_000_000


def test_param_counts_reported_in_plan():
    assert count_params(TopspinNano()) == 71_942
    assert count_params(TopspinLM()) == 350_406


def test_param_budget_under_10m():
    for cls in (TopspinNano, TopspinLM):
        assert count_params(cls()) < BUDGET


def test_forward_shapes():
    obs = torch.randn(5, OBS_DIM)
    for cls in (TopspinNano, TopspinLM):
        logits, value = cls()(obs)
        assert logits.shape == (5, N_ACTIONS)
        assert value.shape == (5,)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()


def test_lm_attention_probe_shape():
    obs = torch.randn(1, OBS_DIM)
    logits, value, atts = TopspinLM()(obs, return_attn=True)
    assert len(atts) == 3
    # sequence = 17 state tokens + 1 query token
    assert atts[0].shape == (1, 4, OBS_DIM + 1, OBS_DIM + 1)
    # causal mask: no token attends to the future
    upper = torch.triu(torch.ones(OBS_DIM + 1, OBS_DIM + 1), 1).bool()
    assert torch.allclose(atts[0][..., upper], torch.zeros_like(atts[0][..., upper]))
    # rows sum to one
    assert torch.allclose(atts[-1].sum(-1), torch.ones_like(atts[-1].sum(-1)), atol=1e-5)


def test_tokenizer_bins_in_range():
    lm = TopspinLM()
    obs = torch.linspace(-5, 5, OBS_DIM).unsqueeze(0)
    tok = lm.tokenize(obs)
    assert tok.min() >= 0 and tok.max() < lm.n_bins
