"""MegaMoE replaces the token dispatcher while keeping the layer's parameters."""

import importlib

import pytest
import torch
import torch.nn.functional as F

from torchturbo.engine.config import MegaMoEConfig
from torchturbo.models.modules.moe.experts import GroupedMLP, MegaMoeGMM
from torchturbo.models.modules.moe.module import ModuleSpec
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.moe_layer import MoELayer, MoESubmodules
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture(autouse=True)
def cpu_dispatch(monkeypatch):
    runtime = CpuRuntime()
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    monkeypatch.setattr(
        importlib.import_module("torchturbo.runtime.runtime"), "_SELECTED_RUNTIME", runtime,
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    get_or_create_ops(device_runtime=runtime, default_policy=OpPolicy.NATIVE)


def _config(*, enable=True, **overrides):
    settings = dict(
        hidden_size=4, moe_ffn_hidden_size=3, num_moe_experts=2,
        gated_linear_unit=True, activation_func=F.silu, moe_router_topk=2,
        moe_router_score_function="sigmoid", moe_router_dtype="fp32",
        mega_moe=MegaMoEConfig(enable=enable),
    )
    settings.update(overrides)
    return MoEConfig(**settings)


def _layer(config, *, layer_number=None):
    return MoELayer(
        config, object(), submodules=MoESubmodules(experts=ModuleSpec(module=GroupedMLP)),
        layer_number=layer_number,
    )


def test_enabled_layer_drops_the_token_dispatcher():
    layer = _layer(_config())
    assert layer.token_dispatcher is None
    assert isinstance(layer.experts, MegaMoeGMM)


def test_disabled_layer_keeps_the_native_path():
    layer = _layer(_config(enable=False))
    assert layer.token_dispatcher is not None
    assert type(layer.experts) is GroupedMLP


def test_expert_parameters_match_the_native_layer():
    # Toggling MegaMoE must not change the checkpoint or optimizer surface.
    native = _layer(_config(enable=False)).experts
    fused = _layer(_config()).experts
    assert {name: tuple(p.shape) for name, p in native.named_parameters()} == {
        name: tuple(p.shape) for name, p in fused.named_parameters()
    }
    assert native.get_muon_parameter_specs().keys() == fused.get_muon_parameter_specs().keys()


def test_context_describes_the_layer_for_the_executor():
    # The clamp limit is per layer, so the layer index selects its entry.
    config = _config(moe_swiglu_limit=[7.0], moe_swiglu_clamp_gate_after_activation=True)
    context = _layer(config, layer_number=0).experts.context
    assert (context.hidden_size, context.intermediate_size) == (4, 3)
    assert (context.num_experts, context.top_k) == (2, 2)
    assert (context.swiglu_limit, context.clamp_after_silu) == (7.0, True)


@pytest.mark.parametrize(("overrides", "message"), [
    pytest.param({"gated_linear_unit": False}, "SwiGLU experts", id="not-glu"),
    pytest.param({"activation_func": F.gelu}, "SwiGLU experts", id="gelu"),
    pytest.param(
        {"moe_apply_probs_on_input": True, "moe_router_topk": 1},
        "before FC2", id="probs-on-input",
    ),
])
def test_enabled_layer_rejects_incompatible_experts(overrides, message):
    with pytest.raises(ValueError, match=message):
        _layer(_config(**overrides))


def test_config_rejects_mega_moe_with_the_flex_dispatcher():
    with pytest.raises(ValueError, match="requires moe.token_dispatcher='alltoall'"):
        _config(moe_token_dispatcher_type="flex")
