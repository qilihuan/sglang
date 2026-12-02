# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Aiter MegaMoEV2 (gfx95) and MegaMoEGfx1250 adapters for the SGLang MegaMoE hooks."""

from __future__ import annotations

import functools
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.moe.fill_padded_rows import _fill_padded_rows
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_is_extend_in_batch,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.srt.utils import is_gfx1250_supported

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

_MORI_SHMEM_READY = False
_MEGA_MOE_INSTANCE: dict = {}
_is_gfx1250 = is_gfx1250_supported()


def _import_aiter_megamoe():
    try:
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
    except ImportError as exc:
        raise ImportError(
            "Aiter MegaMoE requires a package containing MegaMoEV2 and the "
            f"A16W4 shuffle operators. Original import error: {exc}"
        ) from exc

    return SimpleNamespace(
        op=MegaMoEV2,
        shuffle_weight=shuffle_weight_a16w4,
        shuffle_scale=shuffle_scale_a16w4,
    )


def _mtpr() -> int:
    mtpr = int(envs.SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.get())
    if mtpr <= 0 or mtpr & (mtpr - 1):
        raise ValueError(
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR={mtpr} must be a positive power of two"
        )
    return mtpr


def _decode_mtpr() -> int:
    decode_mtpr = int(envs.SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.get())
    if decode_mtpr == 0:
        return 0
    mtpr = _mtpr()
    if decode_mtpr < 0 or decode_mtpr > mtpr or decode_mtpr & (decode_mtpr - 1):
        raise ValueError(
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR={decode_mtpr} must be 0 (off) "
            "or a power of two no larger than "
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR={mtpr}"
        )
    if decode_mtpr == mtpr:
        _warn_decode_mtpr_merged(mtpr)
        return 0
    return decode_mtpr


@functools.cache
def _warn_decode_mtpr_merged(mtpr: int) -> None:
    logger.warning(
        "SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR equals "
        "SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=%d; running one MegaMoE capacity",
        mtpr,
    )


def _capacities() -> tuple[int, ...]:
    decode_mtpr = _decode_mtpr()
    return (decode_mtpr, _mtpr()) if decode_mtpr else (_mtpr(),)


def _is_decode_step_mode(forward_batch: ForwardBatch | None) -> bool:
    # IDLE also runs in prefill steps; _select_mtpr tells the two apart.
    if forward_batch is None:
        return False
    mode = forward_batch.forward_mode
    return (
        mode.is_decode_or_idle() or mode.is_target_verify() or mode.is_draft_extend_v2()
    )


def _select_mtpr(forward_batch: ForwardBatch | None) -> int:
    """The capacity this forward runs with; every EP rank must pick the same one.

    Local token counts, graph buckets and graph-vs-eager can differ across
    ranks (DP counts are gathered only under require_mlp_tp_gather), so only
    the step kind decides.
    """
    mtpr = _mtpr()
    decode_mtpr = _decode_mtpr()
    if not decode_mtpr or not _is_decode_step_mode(forward_batch):
        return mtpr
    if get_is_capture_mode():
        # Decode-step graphs replay only when no DP rank extends
        # (can_run_decode_cuda_graph is min-reduced over the group).
        return decode_mtpr
    # is_extend_in_batch is max-reduced over the DP group.
    return mtpr if get_is_extend_in_batch() else decode_mtpr


def _ep_rank_world():
    parallel = get_parallel()
    return parallel.moe_ep_rank, parallel.moe_ep_size


def _ensure_mori_shmem() -> None:
    global _MORI_SHMEM_READY
    if _MORI_SHMEM_READY:
        return

    import mori.shmem

    group_name = "megamoe_aiter"
    cpu_group = get_parallel().moe_ep_group.cpu_group
    try:
        torch._C._distributed_c10d._register_process_group(group_name, cpu_group)
    except Exception as exc:
        if "already registered" not in str(exc):
            raise
    mori.shmem.shmem_torch_process_group_init(group_name)
    _MORI_SHMEM_READY = True


def build_mega_moe_experts_weights(layer) -> None:
    if getattr(layer, "_mega_moe_weights_built", False):
        return
    if _is_gfx1250:
        # MegaMoEGfx1250 fixes gate_mode=INTERLEAVE; other layouts run silently wrong.
        if not envs.SGLANG_USE_AITER_MOE_GU_ITLV.get():
            raise ValueError(
                "gfx1250 aiter MegaMoE needs interleaved gate/up experts; "
                "unset SGLANG_USE_AITER_MOE_GU_ITLV=0."
            )
        # Only the native-MXFP4 aiter arm in fp8.py produces the shuffled, padded layout.
        if not (
            getattr(layer.w13_weight, "is_shuffled", False)
            and hasattr(layer, "hidden_pad")
            and hasattr(layer, "intermediate_pad")
        ):
            raise ValueError(
                "gfx1250 aiter MegaMoE needs MXFP4 experts loaded through the "
                "aiter MoE path; set SGLANG_USE_AITER=1."
            )
        layer._mega_moe_weights_built = True
        return

    backend = _import_aiter_megamoe()

    def scale_param(name):
        scale = getattr(layer, name, None)
        if scale is None:
            scale = getattr(layer, name + "_inv", None)
        if scale is None:
            raise AttributeError(f"Aiter MegaMoE weight scale {name} is missing")
        return scale

    def shuffle_existing(weight, scale, *, gate_up):
        experts = weight.shape[0]
        shuffled_weight = backend.shuffle_weight(weight, 16, gate_up).contiguous()
        shuffled_scale = backend.shuffle_scale(
            scale.view(-1, scale.shape[-1]), experts, gate_up
        ).contiguous()
        return (
            shuffled_weight.view(torch.uint8).contiguous(),
            shuffled_scale.view(torch.uint8).contiguous(),
        )

    w13_scale = scale_param("w13_weight_scale")
    w2_scale = scale_param("w2_weight_scale")
    layer._mega_w1, layer._mega_w1_scale = shuffle_existing(
        layer.w13_weight.data, w13_scale.data, gate_up=True
    )
    layer._mega_w2, layer._mega_w2_scale = shuffle_existing(
        layer.w2_weight.data, w2_scale.data, gate_up=False
    )

    experts = layer.w13_weight.shape[0]
    layer.w13_weight.data = layer._mega_w1.view(experts, -1)
    w13_scale.data = layer._mega_w1_scale.view(experts, -1)
    layer.w2_weight.data = layer._mega_w2.view(experts, -1)
    w2_scale.data = layer._mega_w2_scale.view(experts, -1)
    layer._mega_moe_weights_built = True


def _get_or_build_mega_moe(
    layer,
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    quant: str,
    swiglu_limit: float,
    mtpr: int,
    state_slots: int,
):
    rank, world = _ep_rank_world()
    shape_key = (rank, world, model_dim, inter_dim, experts, topk, quant, swiglu_limit)
    mega = _MEGA_MOE_INSTANCE.get((*shape_key, mtpr))
    if mega is not None:
        return mega
    _ensure_mori_shmem()
    backend = _import_aiter_megamoe()
    # Construction synchronizes the device and barriers every EP rank, so all
    # capacities are built together on the first (eager) call, in the same order
    # on every rank: a capacity first used later could be inside graph capture.
    for capacity in _capacities():
        key = (*shape_key, capacity)
        if key in _MEGA_MOE_INSTANCE:
            continue
        _MEGA_MOE_INSTANCE[key] = backend.op(
            rank=rank,
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            quant=quant,
            w1=layer._mega_w1,
            w1_scale=layer._mega_w1_scale,
            w2=layer._mega_w2,
            w2_scale=layer._mega_w2_scale,
            max_tok_per_rank=capacity,
            swiglu_limit=swiglu_limit,
            # routed=True builds the fused small_m / large_m routes (when the
            # layout is whitelisted in aiter); forward(max_tokens=...) picks one.
            routed=True,
            large_m_state_slots=state_slots,
        )
        logger.info(
            "Aiter MegaMoE: built capacity max_tok_per_rank=%d (routed, "
            "state_slots=%d, experts=%d, topk=%d, quant=%s)",
            capacity,
            state_slots,
            experts,
            topk,
            quant,
        )
    return _MEGA_MOE_INSTANCE[(*shape_key, mtpr)]


def _get_or_build_mega_moe_gfx1250(
    layer, *, model_dim: int, experts: int, topk: int, swiglu_limit: float, mtpr: int
):
    from aiter import QuantType
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import MegaMoEGfx1250
    from aiter.ops.flydsl.moe_common import GateMode

    from sglang.srt.layers.moe.moe_runner.aiter import _aiter_activation
    from sglang.srt.layers.moe.token_dispatcher.moriep import _init_cco_communicator

    rank, world = _ep_rank_world()
    # Padded intermediate size of the stored [E, 2 * inter, model_dim // 2] w13.
    inter_dim = layer.w13_weight.shape[1] // 2
    activation = _aiter_activation(layer.moe_runner_config)
    key = (
        rank,
        world,
        model_dim,
        inter_dim,
        experts,
        topk,
        activation,
        swiglu_limit,
        layer.hidden_pad,
        layer.intermediate_pad,
        mtpr,
    )
    mega = _MEGA_MOE_INSTANCE.get(key)
    if mega is None:
        # Dispatch window plus fused-combine staging, doubled for headroom;
        # this aiter has no required_vmm_bytes().
        arena_bytes = 2 * (world + topk) * mtpr * model_dim * 2 + (1 << 28)
        comm = _init_cco_communicator(
            group=get_parallel().moe_ep_group,
            instance_id=0,
            per_rank_vmm_gb=-(-arena_bytes // (1 << 30)),
        )
        mega = MegaMoEGfx1250(
            communicator=comm,
            rank=rank,
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            max_tokens_per_rank=mtpr,
            activation=activation,
            gate_mode=GateMode.INTERLEAVE.value,
            quant_type=QuantType.per_1x32,
            hidden_pad=layer.hidden_pad,
            intermediate_pad=layer.intermediate_pad,
            swiglu_limit=swiglu_limit,
            # The flydsl dispatch does not pack received rows from slot 0, so the
            # receive bound below would cut live rows; mori packs them.
            dispatch_backend="mori",
            dispatch_wire="bf16",
        )
        comm.barrier()
        _MEGA_MOE_INSTANCE[key] = mega
    return mega


def _recv_token_bound(num_tokens: int, ep_world: int, max_recv: int) -> int | None:
    # Dispatch de-duplicates per destination rank, so a rank receives at most
    # the group's token total; a python int keeps the GEMM grid graph-static.
    # An idle rank still dispatches one dummy row with real expert ids.
    # Without an MLP all-gather the list holds only the local count.
    # Prefill graphs may replay a different bucket on each DP rank, so a bound
    # captured from one rank's bucket can drop rows its peers send.
    if get_flags().dp.capturing_prefill_graph:
        return None
    global_num_tokens = get_dp_global_num_tokens()
    if (
        not isinstance(global_num_tokens, (list, tuple))
        or len(global_num_tokens) != ep_world
        or not all(isinstance(n, int) for n in global_num_tokens)
        or is_dsa_enable_prefill_cp()
    ):
        return None
    bound = max(sum(max(n, 1) for n in global_num_tokens), num_tokens)
    return bound if bound < max_recv else None


def _max_rows_over_ep_ranks(local_rows: int, forward_batch) -> int:
    """Rows of this call on the largest EP rank (graph padding counted).

    Every EP rank must pass the same value: it selects the MegaMoE route
    (small_m / large_m) and a mismatch hangs the persistent kernels. During graph
    capture every DP rank captures the same padded batch. Eagerly the batch carries
    the per-rank counts under attention DP; without them take a MAX all-reduce.
    """
    if get_is_capture_mode():
        return max(local_rows, 1)
    _, ep_world = _ep_rank_world()
    counts = None
    if forward_batch is not None:
        counts = getattr(forward_batch, "global_num_tokens_padded_cpu", None)
        if counts is None:
            counts = getattr(forward_batch, "global_num_tokens_cpu", None)
    if counts is not None and len(counts) == ep_world:
        return max(max(counts), local_rows, 1)
    rows = torch.tensor([local_rows], dtype=torch.int32, device="cuda")
    torch.distributed.all_reduce(
        rows,
        op=torch.distributed.ReduceOp.MAX,
        group=get_parallel().moe_ep_group.device_group,
    )
    return max(int(rows.item()), 1)


def should_use_mega_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    # No fallback: once the experts are in the MegaMoE layout only MegaMoE can run
    # them. A batch over capacity fails the assert in _run_mega_routed instead of
    # silently running the wrong kernel.
    return get_moe_a2a_backend().is_megamoe() and getattr(
        moe.experts, "_mega_moe_weights_built", False
    )


_VERIFIED_LAYERS: set = set()


def _verify_placement(moe) -> None:
    """Debug: is the running rank's expert placement the one in the metadata, and
    do its mega weights equal the checkpoint's (shuffled) weights of the logical
    experts the map assigns to the local slots?"""
    import json
    import os

    from safetensors import safe_open

    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    rank, world = _ep_rank_world()
    layer = moe.layer_id
    md = get_global_expert_location_metadata()
    p2l = md.physical_to_logical_map_cpu[layer]
    epr = p2l.shape[0] // world
    local = p2l[rank * epr : (rank + 1) * epr].tolist()
    backend = _import_aiter_megamoe()
    root = moe.config._name_or_path
    wmap = json.load(open(os.path.join(root, "model.safetensors.index.json")))[
        "weight_map"
    ]
    handles = {}

    def tensor(name):
        f = wmap[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(root, f), "pt", device="cpu")
        return handles[f].get_tensor(name)

    def expected(e):
        pre = f"model.layers.{layer}.mlp.experts.{e}."
        w1 = torch.cat([tensor(pre + "gate_proj.weight"), tensor(pre + "up_proj.weight")], 0)
        s1 = torch.cat(
            [tensor(pre + "gate_proj.weight_scale"), tensor(pre + "up_proj.weight_scale")], 0
        )
        w2, s2 = tensor(pre + "down_proj.weight"), tensor(pre + "down_proj.weight_scale")
        dev = moe.experts._mega_w1.device
        out = []
        for w, sc, gu in ((w1, s1, True), (w2, s2, False)):
            ws = backend.shuffle_weight(w[None].to(dev), 16, gu).contiguous()
            ss = backend.shuffle_scale(sc.to(dev).view(-1, sc.shape[-1]), 1, gu)
            out.append((ws.view(torch.uint8).reshape(-1), ss.view(torch.uint8).reshape(-1)))
        return out

    res = []
    for j in (0, 7, 31):
        e = local[j]
        (w1, s1), (w2, s2) = expected(e)
        mw1 = moe.experts._mega_w1.reshape(epr + 1, -1)[j]
        ms1 = moe.experts._mega_w1_scale.reshape(epr + 1, -1)[j]
        mw2 = moe.experts._mega_w2.reshape(epr + 1, -1)[j]
        ms2 = moe.experts._mega_w2_scale.reshape(epr + 1, -1)[j]
        ok = (
            torch.equal(mw1, w1) and torch.equal(ms1, s1)
            and torch.equal(mw2, w2) and torch.equal(ms2, s2)
        )
        ident = rank * epr + j
        res.append((j, e, ident, ok))
    logger.info(
        "MegaMoE placement check layer=%d ep_rank=%d p2l[:16]=%s local_p2l[:8]=%s "
        "identity=%s (slot, logical, identity_logical, weights_match_checkpoint)=%s",
        layer,
        rank,
        p2l[:16].tolist(),
        local[:8],
        local == list(range(rank * epr, (rank + 1) * epr)),
        res,
    )


_ROUTE_COUNTS = {"small": 0, "large": 0}


def _check_route_agreement(max_tokens: int) -> None:
    """Debug: every EP rank must pass the same max_tokens (same route)."""
    t = torch.tensor([max_tokens], dtype=torch.int32, device="cuda")
    lo, hi = t.clone(), t.clone()
    group = get_parallel().moe_ep_group.device_group
    torch.distributed.all_reduce(lo, op=torch.distributed.ReduceOp.MIN, group=group)
    torch.distributed.all_reduce(hi, op=torch.distributed.ReduceOp.MAX, group=group)
    lo_i, hi_i = int(lo.item()), int(hi.item())
    assert lo_i == hi_i, (
        f"MegaMoE max_tokens differs across EP ranks: local={max_tokens} "
        f"min={lo_i} max={hi_i}"
    )
    _ROUTE_COUNTS["small" if max_tokens <= 512 else "large"] += 1
    n = _ROUTE_COUNTS["small"] + _ROUTE_COUNTS["large"]
    if n % 5000 == 0:
        logger.info("MegaMoE route check ok: %s over %d eager calls", _ROUTE_COUNTS, n)


_EXPERT_STATS = None
_EXPERT_STATS_SEEN = 0.0


def _record_expert_stats(moe, forward_batch, topk_ids: torch.Tensor, experts: int):
    """Debug: counts[stage, layer, id] of the MegaMoE-layout ids (id == experts:
    masked). Stage 0 = extend, 1 = decode. Graph-safe (scatter_add on a resident
    tensor); dumped when `<dir>/dump` changes (checked on eager layer calls)."""
    import os

    global _EXPERT_STATS, _EXPERT_STATS_SEEN
    d = envs.SGLANG_AMD_MEGA_EXPERT_STATS_DIR.get()
    layers = moe.config.num_hidden_layers + int(
        getattr(moe.config, "num_nextn_predict_layers", 0) or 0
    )
    if _EXPERT_STATS is None:
        _EXPERT_STATS = torch.zeros(
            (2, layers, experts + 1), dtype=torch.int64, device=topk_ids.device
        )
    stage = 0 if (forward_batch is not None and forward_batch.forward_mode.is_extend()) else 1
    flat = topk_ids.reshape(-1).to(torch.int64).clamp_(0, experts)
    _EXPERT_STATS[stage, moe.layer_id].scatter_add_(
        0, flat, torch.ones_like(flat)
    )
    if not get_is_capture_mode() and moe.layer_id == moe.config.num_hidden_layers - 1:
        try:
            m = os.stat(os.path.join(d, "dump")).st_mtime
        except OSError:
            return
        if m != _EXPERT_STATS_SEEN:
            first = _EXPERT_STATS_SEEN == 0.0
            _EXPERT_STATS_SEEN = m
            if not first:
                rank, _ = _ep_rank_world()
                with open(os.path.join(d, "dump")) as f:
                    label = f.read().strip() or "w"
                torch.save(_EXPERT_STATS.cpu(), os.path.join(d, f"{label}_r{rank}.pt"))
            _EXPERT_STATS.zero_()


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch | None = None,
    input_ids_global: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    overlap = _should_overlap_shared_and_routed(moe, num_tokens)
    if overlap:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        shared_output = moe._forward_shared_experts(hidden_states)
        stream_context = torch.cuda.stream(moe.alt_stream)
    else:
        shared_output = moe._forward_shared_experts(hidden_states)
        stream_context = nullcontext()

    with stream_context:
        output = _run_mega_routed(moe, hidden_states, forward_batch, input_ids_global)
    if overlap:
        current_stream.wait_stream(moe.alt_stream)
    if shared_output is not None:
        output.add_(shared_output)
    return output


def _should_overlap_shared_and_routed(
    moe: DeepseekV2MoE,
    num_tokens: int,
) -> bool:
    if envs.SGLANG_AITER_MEGA_RANK_SYNC.get():
        return False
    return (
        moe.alt_stream is not None
        and moe.num_fused_shared_experts == 0
        and num_tokens > 0
        and get_is_capture_mode()
    )


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch | None,
    input_ids_global: torch.Tensor | None,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    hidden_size = moe.config.hidden_size
    topk = moe.config.num_experts_per_tok + moe.num_fused_shared_experts
    experts = moe.experts.num_experts
    if num_tokens:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        topk_output = moe.topk(
            hidden_states,
            router_logits,
            **topk_kwargs,
        )
        x_in = hidden_states
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights = topk_output.topk_weights.to(torch.float32)
        num_token_non_padded, _ = moe.topk.routing_inputs()
        # gfx1250 dispatch sends each id to its owner rank and has no sentinel.
        if not _is_gfx1250 and num_token_non_padded is not None:
            _fill_padded_rows(
                topk_ids,
                num_token_non_padded,
                experts,
            )
    else:
        rank_sync = envs.SGLANG_AITER_MEGA_RANK_SYNC.get()
        x_in = (
            hidden_states.new_ones((1, hidden_size))
            if rank_sync
            else hidden_states.new_zeros((1, hidden_size))
        )
        if rank_sync or _is_gfx1250:
            ep_rank, ep_world = _ep_rank_world()
            local_experts = experts // ep_world
            # Keep the dummy ids on this rank even when topk > local_experts.
            topk_ids = (
                ep_rank * local_experts
                + torch.arange(topk, device=hidden_states.device, dtype=torch.int32)
                % local_experts
            ).unsqueeze(0)
            topk_weights = (
                hidden_states.new_full((1, topk), 1.0 / topk, dtype=torch.float32)
                if rank_sync
                else hidden_states.new_zeros((1, topk), dtype=torch.float32)
            )
        else:
            topk_ids = torch.full(
                (1, topk),
                experts,
                device=hidden_states.device,
                dtype=torch.int32,
            )
            topk_weights = hidden_states.new_zeros((1, topk), dtype=torch.float32)

    selected_mtpr = _select_mtpr(forward_batch)
    x_in = x_in.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    assert x_in.shape[0] <= selected_mtpr, (
        f"Aiter MegaMoE local tokens {x_in.shape[0]} exceed MTPR {selected_mtpr}"
    )
    swiglu_limit = float(getattr(moe.config, "swiglu_limit", 0.0) or 0.0)
    if _is_gfx1250:
        mega = _get_or_build_mega_moe_gfx1250(
            moe.experts,
            model_dim=hidden_size,
            experts=experts,
            topk=topk,
            swiglu_limit=swiglu_limit,
            mtpr=selected_mtpr,
        )
        _, ep_world = _ep_rank_world()
        output = mega.forward(
            x_in,
            topk_weights,
            topk_ids,
            w1=moe.experts.w13_weight,
            w2=moe.experts.w2_weight,
            w1_scale=moe.experts.w13_weight_scale_inv,
            w2_scale=moe.experts.w2_weight_scale_inv,
            recv_token_bound=_recv_token_bound(
                x_in.shape[0], ep_world, ep_world * selected_mtpr
            ),
        )[:num_tokens]
    else:
        mega = _get_or_build_mega_moe(
            moe.experts,
            model_dim=hidden_size,
            inter_dim=moe.config.moe_intermediate_size,
            experts=experts,
            topk=topk,
            quant=envs.SGLANG_AMD_FLYDSL_MEGA_QUANT.get() or "a8w4",
            swiglu_limit=swiglu_limit,
            mtpr=selected_mtpr,
            state_slots=moe.config.num_hidden_layers
            + int(getattr(moe.config, "num_nextn_predict_layers", 0) or 0),
        )
        # One operator serves every layer: bind this layer's weights and its
        # large_m protocol-state slot (the layer id) before the call.
        mega.bind_layer(
            moe.layer_id,
            moe.experts._mega_w1,
            moe.experts._mega_w1_scale,
            moe.experts._mega_w2,
            moe.experts._mega_w2_scale,
        )
        max_tokens = _max_rows_over_ep_ranks(x_in.shape[0], forward_batch)
        assert max_tokens <= selected_mtpr, (
            f"Aiter MegaMoE rows on the largest EP rank {max_tokens} exceed MTPR "
            f"{selected_mtpr}"
        )
        if (
            envs.SGLANG_AMD_MEGA_VERIFY_PLACEMENT.get()
            and not get_is_capture_mode()
            and moe.layer_id in (3, 40, 77)
            and moe.layer_id not in _VERIFIED_LAYERS
        ):
            _VERIFIED_LAYERS.add(moe.layer_id)
            _verify_placement(moe)
        if envs.SGLANG_AMD_MEGA_ROUTE_CHECK.get() and not get_is_capture_mode():
            _check_route_agreement(max_tokens)
        if envs.SGLANG_AMD_MEGA_EXPERT_STATS_DIR.get() and num_tokens:
            _record_expert_stats(moe, forward_batch, topk_ids, experts)
        output = mega.forward(
            x_in, topk_weights, topk_ids, max_tokens=max_tokens, slice_output=False
        )[:num_tokens]

    if not moe.routed_scaling_factor_fused_in_topk:
        output.mul_(moe.routed_scaling_factor)
    return output
