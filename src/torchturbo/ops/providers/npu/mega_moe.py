"""HyperMulticore MegaMoE expert execution on Ascend NPUs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable
from weakref import WeakKeyDictionary

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...moe import MegaMoEContext, get_expert_indices
from ...registry import register_op

if TYPE_CHECKING:
    from hyper_multicore import MegaMoeExperts


def _import_hyper_multicore():
    """Return the MegaMoE entry points required by this provider."""
    from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters

    return MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters


class _ExecutorCache:
    """Own one MegaMoE executor per layer and group them for shared workspace."""

    def __init__(self) -> None:
        self._executors: WeakKeyDictionary[MegaMoEContext, MegaMoeExperts] = (
            WeakKeyDictionary()
        )

    def get(self, context: MegaMoEContext) -> MegaMoeExperts:
        """Return this layer's executor, building it on first use."""
        executor = self._executors.get(context)
        if executor is None:
            executor = self._executors[context] = self._build(context)
        return executor

    def share(self, contexts: Iterable[MegaMoEContext]) -> None:
        """Group compatible layers onto one execution workspace.

        MegaMoE requires this before any member runs its first forward.
        Layers whose effective settings differ form separate groups.
        """
        MegaMoeExperts, _, _ = _import_hyper_multicore()
        groups: dict[tuple, list[MegaMoeExperts]] = {}
        for context in contexts:
            groups.setdefault(context.executor_key(), []).append(self.get(context))
        for members in groups.values():
            if len(members) > 1:
                MegaMoeExperts.share_execution_resources(members)

    @staticmethod
    def _build(context: MegaMoEContext) -> MegaMoeExperts:
        """Construct a parameterless executor for one layer's settings."""
        MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters = (
            _import_hyper_multicore()
        )
        ep_size = torch.distributed.get_world_size(context.ep_group)
        if ep_size <= 1:
            raise ValueError("MegaMoE requires expert parallelism with ep_size > 1.")
        if context.num_experts % ep_size:
            raise ValueError(
                "MegaMoE requires the global expert count to divide by the EP size."
            )
        # A zero limit means no clamping, which MegaMoE expresses as None.
        limit = context.swiglu_limit or None
        return MegaMoeExperts(
            hidden_size=context.hidden_size,
            intermediate_size=context.intermediate_size,
            num_experts=context.num_experts,
            top_k=context.top_k,
            ep_group=context.ep_group,
            activation=SwiGLUParameters(
                clamp_limit=limit,
                clamp_after_silu=bool(limit and context.clamp_after_silu),
            ),
            # TorchTurbo weights activations between SwiGLU and FC2.
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
        )


@register_op(
    op_name="mega_moe",
    impl_name="hmc_mega_moe",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class HmcMegaMoe(OpImpl):
    """Run dispatch, the expert projections and combine in one megakernel."""

    def __init__(self) -> None:
        self.cache = _ExecutorCache()

    def available(self) -> bool:
        try:
            _import_hyper_multicore()
        except (ImportError, OSError):
            return False
        return True

    def __call__(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor],
        context: MegaMoEContext,
        expert_indices: torch.Tensor | None = None,
        training: bool = True,
    ) -> torch.Tensor:
        if hidden_states.dtype != torch.bfloat16:
            raise ValueError("MegaMoE requires BF16 expert activations.")
        rows = hidden_states.numel() // context.hidden_size
        if probs.shape != (rows, context.num_experts):
            raise ValueError(
                "MegaMoE requires dense router weights shaped [tokens, experts]."
            )
        indices = expert_indices
        if indices is None:
            indices = get_expert_indices(routing_map)
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("MegaMoE requires integer expert IDs.")
        indices = indices.reshape(rows, context.top_k)
        self._validate_weights(expert_weights, context)
        executor = self.cache.get(context)
        if executor.training != training:
            executor.train(training)
        return executor(
            hidden_states,
            indices.int(),
            probs.gather(1, indices.long()),
            expert_weights=expert_weights,
        )

    def share_resources(self, contexts: Iterable[MegaMoEContext]) -> None:
        """Group compatible layers before any of them runs its first forward."""
        self.cache.share(contexts)

    @staticmethod
    def _validate_weights(
        weights: tuple[torch.Tensor, torch.Tensor], context: MegaMoEContext,
    ) -> None:
        """Check the local EIO expert weights against this layer's settings."""
        gate_up, down = weights
        if gate_up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16:
            raise ValueError("MegaMoE requires BF16 expert weights.")
        local_experts = context.num_experts // torch.distributed.get_world_size(
            context.ep_group
        )
        expected = (
            (local_experts, context.hidden_size, 2 * context.intermediate_size),
            (local_experts, context.intermediate_size, context.hidden_size),
        )
        for weight, shape in zip(weights, expected):
            if tuple(weight.shape) != shape:
                raise ValueError(
                    f"MegaMoE expert weight has shape {tuple(weight.shape)}, "
                    f"expected the EIO layout {shape}."
                )
