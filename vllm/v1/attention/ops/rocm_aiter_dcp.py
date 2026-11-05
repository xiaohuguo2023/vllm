# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm AITER mailbox collectives for decode-context-parallel MLA."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


def _mailbox_available(group: "GroupCoordinator") -> bool:
    if not envs.VLLM_ROCM_USE_AITER_DCP_MAILBOX or not current_platform.is_rocm():
        return False
    if not all(in_the_same_node_as(group.cpu_group, source_rank=0)):
        return False
    try:
        import aiter.ops.flydsl.dcp_mailbox  # noqa: F401

        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.platforms.rocm import on_gfx950

        return rocm_aiter_ops.is_enabled() and on_gfx950()
    except ImportError:
        return False


class _WorkspaceLanes:
    def __init__(self, workspaces: list[Any], max_num_tokens: int) -> None:
        self.workspaces = workspaces
        self.max_num_tokens = max_num_tokens

    def current(self) -> Any:
        lane = dbo_current_ubatch_id()
        if not 0 <= lane < len(self.workspaces):
            raise ValueError(
                f"AITER DCP mailbox lane {lane} exceeds {len(self.workspaces)} slots"
            )
        return self.workspaces[lane]


def try_create_aiter_query_gather(
    group: "GroupCoordinator",
    device: torch.device,
    max_num_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
    padded_num_heads: int | None,
    fallback: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    if not _mailbox_available(group):
        return None
    if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return None
    words_per_head = head_dim * torch.empty((), dtype=dtype).element_size() // 4
    if words_per_head % 2 or words_per_head > 256:
        return None

    from aiter.ops.flydsl.dcp_mailbox import GatherWorkspace, dcp_query_gather

    capacity = min(max_num_tokens, envs.VLLM_ROCM_AITER_DCP_MAILBOX_MAX_TOKENS)
    gathered_heads = group.world_size * heads_per_rank
    padded_heads = padded_num_heads or gathered_heads
    lanes = _WorkspaceLanes(
        [
            GatherWorkspace(
                group,
                device,
                heads_per_rank,
                head_dim,
                dtype,
                padded_heads,
                capacity,
            )
            for _ in range(num_ubatches)
        ],
        capacity,
    )

    def gather(query: torch.Tensor) -> torch.Tensor:
        if query.shape[0] > lanes.max_num_tokens:
            return fallback(query)
        return dcp_query_gather(lanes.current(), query)

    return gather


def try_create_aiter_lse_combine(
    group: "GroupCoordinator",
    device: torch.device,
    max_num_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
    is_lse_base_on_e: bool,
    fallback: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor] | None:
    if not _mailbox_available(group) or dtype != torch.bfloat16:
        return None
    if head_dim % 4 or not 4 * group.world_size <= head_dim <= 4096:
        return None

    from aiter.ops.flydsl.dcp_mailbox import CombineWorkspace, dcp_lse_combine

    capacity = min(max_num_tokens, envs.VLLM_ROCM_AITER_DCP_MAILBOX_MAX_TOKENS)
    lanes = _WorkspaceLanes(
        [
            CombineWorkspace(
                group,
                device,
                heads_per_rank,
                head_dim,
                capacity,
            )
            for _ in range(num_ubatches)
        ],
        capacity,
    )

    def combine(
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if partial_output.shape[0] > lanes.max_num_tokens:
            return fallback(
                partial_output,
                partial_lse,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
            )
        return dcp_lse_combine(
            lanes.current(),
            partial_output,
            partial_lse,
            base_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )

    return combine
