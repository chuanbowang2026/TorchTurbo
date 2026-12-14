"""MegaMoE provider contract checks that run without the HyperMulticore runtime."""

import pytest
import torch

from torchturbo.ops.moe import MegaMoEContext
from torchturbo.ops.providers.npu.mega_moe import HmcMegaMoe


@pytest.fixture(autouse=True)
def single_rank_group(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)


def _context(**overrides):
    settings = dict(
        ep_group=object(), num_experts=4, top_k=2, hidden_size=8, intermediate_size=6,
    )
    settings.update(overrides)
    return MegaMoEContext(**settings)


def _weights(context, local_experts=2):
    return (
        torch.zeros(
            local_experts, context.hidden_size, 2 * context.intermediate_size,
            dtype=torch.bfloat16,
        ),
        torch.zeros(
            local_experts, context.intermediate_size, context.hidden_size,
            dtype=torch.bfloat16,
        ),
    )


def _call(provider, context, **overrides):
    rows = overrides.pop("rows", 3)
    arguments = dict(
        hidden_states=torch.zeros(rows, context.hidden_size, dtype=torch.bfloat16),
        probs=torch.zeros(rows, context.num_experts),
        routing_map=torch.zeros(rows, context.num_experts, dtype=torch.bool),
        expert_weights=_weights(context),
        context=context,
        expert_indices=torch.zeros(rows, context.top_k, dtype=torch.int64),
    )
    arguments.update(overrides)
    return provider(**arguments)


def test_context_groups_matching_layers_and_separates_others():
    group = object()
    base = _context(ep_group=group)
    same = _context(ep_group=group)
    assert base.executor_key() == same.executor_key()
    assert base.executor_key() != _context(ep_group=group, top_k=1).executor_key()
    assert base.executor_key() != _context(ep_group=object()).executor_key()


def test_zero_swiglu_limit_means_no_clamping():
    # MegaMoE expresses "no clamp" as None, while the model config uses 0.0.
    limit = _context(swiglu_limit=0.0, clamp_after_silu=True).executor_key()[5:7]
    assert limit == (None, False)
    assert _context(swiglu_limit=7.0, clamp_after_silu=True).executor_key()[5:7] == (7.0, True)


@pytest.mark.parametrize(("overrides", "message"), [
    pytest.param({"hidden_states": torch.zeros(3, 8)}, "BF16 expert activations", id="dtype"),
    pytest.param({"probs": torch.zeros(3, 2)}, "dense router weights", id="probs"),
    pytest.param(
        {"expert_indices": torch.zeros(3, 2, dtype=torch.float32)},
        "integer expert IDs", id="indices",
    ),
])
def test_provider_rejects_mismatched_routes(overrides, message):
    context = _context()
    with pytest.raises(ValueError, match=message):
        _call(HmcMegaMoe(), context, **overrides)


def test_provider_rejects_non_eio_weight_shapes():
    context = _context()
    gate_up, down = _weights(context)
    with pytest.raises(ValueError, match="EIO layout"):
        _call(HmcMegaMoe(), context, expert_weights=(gate_up.transpose(1, 2).contiguous(), down))


def test_provider_rejects_float32_expert_weights():
    context = _context()
    gate_up, down = _weights(context)
    with pytest.raises(ValueError, match="BF16 expert weights"):
        _call(HmcMegaMoe(), context, expert_weights=(gate_up.float(), down.float()))


def test_availability_follows_the_optional_dependency():
    try:
        import hyper_multicore  # noqa: F401
    except ImportError:
        expected = False
    else:
        expected = True
    assert HmcMegaMoe().available() is expected
