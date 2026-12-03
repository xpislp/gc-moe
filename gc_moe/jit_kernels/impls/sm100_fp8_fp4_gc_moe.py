"""Prepare the three CuTe GC role cubins and live TensorMaps for a call.

The supported H/I and token ranges are checked before graph launch. Each
role's PTX/cubin export is owned by its compile, including concurrent ranks.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from math import inf
import os
from pathlib import Path
import re

from cutlass import Float32, Uint32
from cutlass.cute.runtime import from_dlpack
import torch
from cuda.bindings import driver as cu

from ...comm.gc_barrier import DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS
from ...common.tma_copy import use_small_tile_path
from ...impls.sm100_fp8_fp4_gc_moe import GCMoERoleKernel
from ...layout.gc_moe import (
    MAX_RANKS,
    align,
    ceil_div,
)
from ...runtime.gc_moe import RoleBinary, get_context
from ...runtime.jit import (
    COMPILE_LOCK,
    PTXAS_OPTIONS,
    CompilerIdentity,
    assemble_ptx,
    compile_kernel,
    compiler_identity,
    device_compile_target,
    ptx_target,
)
from ..heuristics.gc_moe import (
    get_combine_geometry,
    get_role_config,
    get_ll_role_config,
    num_max_live_pool_blocks,
)
from .runtime_utils import (
    TmaDescriptorSpec,
    make_tma_2d_desc,
    make_tma_sf_desc,
    make_tma_weights_2d_desc,
    make_tma_weights_3d_desc,
)


@dataclass(frozen=True)
class GCTmaPlan:
    """Original eighteen maps, optionally followed by four fused-SE prefix maps."""

    l1_acts: TmaDescriptorSpec
    l1_acts_sf: TmaDescriptorSpec
    l1_weights: TmaDescriptorSpec
    l1_weights_sf: TmaDescriptorSpec
    l1_output: TmaDescriptorSpec
    l2_acts: TmaDescriptorSpec
    l2_acts_sf: TmaDescriptorSpec
    l2_weights: TmaDescriptorSpec
    l2_weights_sf: TmaDescriptorSpec
    shared_l1_acts: TmaDescriptorSpec
    shared_l1_acts_sf: TmaDescriptorSpec
    shared_l1_weights: TmaDescriptorSpec
    shared_l1_weights_sf: TmaDescriptorSpec
    shared_l1_output: TmaDescriptorSpec
    shared_l2_acts: TmaDescriptorSpec
    shared_l2_acts_sf: TmaDescriptorSpec
    shared_l2_weights: TmaDescriptorSpec
    shared_l2_weights_sf: TmaDescriptorSpec

    l1_acts_16: TmaDescriptorSpec | None = None
    l2_acts_16: TmaDescriptorSpec | None = None
    l1_acts_24: TmaDescriptorSpec | None = None
    l2_acts_24: TmaDescriptorSpec | None = None

    def ordered(self) -> tuple[TmaDescriptorSpec, ...]:
        values = tuple(getattr(self, name) for name in self.__dataclass_fields__)
        optional = values[18:]
        if any(value is None for value in optional):
            if not all(value is None for value in optional):
                raise ValueError('prefix maps must be all absent or all present')
            return values[:18]
        return values


def build_gc_tma_plan(config, sym_buffer, l1_weights, l2_weights,
                      shared_l1_weights=None, shared_l2_weights=None,
                      shared_weight_gran_k: int = 32) -> GCTmaPlan:
    """Describe routed/shared tensors; encode with live pointers at launch.

    Each weight tuple's [0] tensor is the tile-repacked payload prepared by
    the caller; scale factors and activations use their original storage.
    """
    bk, bn = config.block_k, config.block_n
    h, i = sym_buffer.hidden, sym_buffer.intermediate_hidden
    sf_m = config.sf_block_m
    ring, sf_ring = sym_buffer.layout.ring_tokens, sym_buffer.layout.sf_ring_tokens
    shared_count = sym_buffer.num_shared_experts
    shared_i = shared_count * i
    if shared_weight_gran_k not in (32, 128):
        raise ValueError('shared UE8M0 K granularity must be 32 or 128')
    if bool(shared_l1_weights) != bool(shared_l2_weights) or \
            bool(shared_l1_weights) != bool(shared_count):
        raise ValueError('shared tensors and expert count disagree')
    def acts(t, inner, outer, block_inner, block_outer, swizzle):
        return make_tma_2d_desc(t, inner, outer, block_inner, block_outer,
                         t.stride(-2), swizzle)

    def scales(t, mn, k, block_mn, gran, groups):
        return make_tma_sf_desc(t, mn, k, block_mn, gran, groups,
                     (bk + gran * 4 - 1) // (gran * 4), t.stride(-1))

    routed = (
        acts(sym_buffer.l1_acts, h, ring, bk, config.load_m, config.swizzle_acts),
        scales(sym_buffer.l1_acts_sf, sf_ring, h, sf_m, 32, 1),
        make_tma_weights_3d_desc(l1_weights[0], bk, bn, swizzle=config.swizzle_weights),
        scales(l1_weights[1], 2 * i, h, bn, 32,
               sym_buffer.num_experts // sym_buffer.group.size()),
        acts(sym_buffer.l2_acts, i, ring, bn // 2,
             config.store_m_l1, config.swizzle_output),
        acts(sym_buffer.l2_acts, i, ring, bk, config.load_m, config.swizzle_acts),
        scales(sym_buffer.l2_acts_sf, sf_ring, i, sf_m, 32, 1),
        make_tma_weights_3d_desc(l2_weights[0], bk, bn, swizzle=config.swizzle_weights),
        scales(l2_weights[1], h, i, bn, 32,
               sym_buffer.num_experts // sym_buffer.group.size()),
    )
    if shared_count:
        shared_sf_tokens = sym_buffer.shared_l1_acts_sf.shape[0]
        shared = (
            acts(sym_buffer.shared_l1_acts, h,
                 sym_buffer.num_max_tokens_per_rank, bk, config.load_m, config.swizzle_acts),
            scales(sym_buffer.shared_l1_acts_sf, shared_sf_tokens,
                   h, sf_m, 32, 1),
            make_tma_weights_2d_desc(shared_l1_weights[0], bk, bn, swizzle=config.swizzle_weights),
            scales(shared_l1_weights[1], 2 * shared_i, h, bn,
                   shared_weight_gran_k, 1),
            acts(sym_buffer.shared_l2_acts, shared_i,
                 sym_buffer.num_max_tokens_per_rank, bn // 2,
                 config.store_m_l1, config.swizzle_output),
            acts(sym_buffer.shared_l2_acts, shared_i,
                 sym_buffer.num_max_tokens_per_rank, bk, config.load_m, config.swizzle_acts),
            scales(sym_buffer.shared_l2_acts_sf,
                   sym_buffer.shared_l2_acts_sf.shape[0],
                   shared_i, sf_m, 32, 1),
            make_tma_weights_2d_desc(shared_l2_weights[0], bk, bn, swizzle=config.swizzle_weights),
            scales(shared_l2_weights[1], h, shared_i, bn,
                   shared_weight_gran_k, 1),
        )
    else:
        # Supply routed maps in unused shared positions.
        shared = routed
    narrow = tuple(acts(t, inner, ring, bk, min(rows, config.load_m),
                        config.swizzle_acts)
                   for rows in (16, 24)
                   for t, inner in ((sym_buffer.l1_acts, h),
                                    (sym_buffer.l2_acts, i))) \
        if use_small_tile_path(shared_count, config.load_m * 2) else ()
    return GCTmaPlan(*routed, *shared, *narrow)

def _get_gc_moe_nvlink_barrier_timeout_secs() -> int:
    """Read the positive signed-decimal int32 barrier timeout."""
    name = 'GC_MOE_NVLINK_BARRIER_TIMEOUT_SECS'
    value = os.getenv(name)
    if value is None or value == '':
        return DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS
    if re.fullmatch(r"[ \t\n\v\f\r]*[+-]?[0-9]+", value, re.ASCII) is None:
        raise ValueError(f"Invalid {name}: {value}")
    try:
        seconds = int(value, 10)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}: {value}") from exc
    if not 0 < seconds <= 2_147_483_647:
        raise ValueError(f"Invalid {name}: {value}")
    return seconds


def _routed_weight_linger(config, num_topk: int) -> bool:
    """Linger when the uniform-routing estimate gives an expert two or more m-blocks.

    The gate compares average tokens per expert against the tile, so skewed
    routing can leave some experts below one m-block and others above it.
    """
    tokens_per_expert = ceil_div(config.tokens * num_topk, config.local_experts)
    return tokens_per_expert >= 2 * config.block_m


def _compiler_identity(target: str) -> CompilerIdentity:
    return compiler_identity(target, GCMoERoleKernel.__call__,
                             Path(__file__).resolve().parents[2], 'gc_moe_role')


@dataclass
class _Prepared:
    maps: bytes
    binaries: tuple[RoleBinary, RoleBinary, RoleBinary]
    # Hold both payload and SF storage for every graph using these maps.
    keepalive: tuple = ()


# Lifetime owner of loaded weights used by TensorMaps and child/outer graphs.
# Entries remain alive; no cache clear may release in-flight graph resources.
_CACHE: dict[tuple, _Prepared] = {}
_BINARY_CACHE: dict[tuple, tuple[RoleBinary, RoleBinary, RoleBinary]] = {}


def _get_or_compile_binaries(key: tuple, identity: CompilerIdentity,
                             target: str, compile_roles) -> tuple[RoleBinary, RoleBinary, RoleBinary]:
    """Publish a complete cubin set once, after compiler identity is stable."""
    with COMPILE_LOCK:
        binaries = _BINARY_CACHE.get(key)
        if binaries is None:
            binaries = tuple(compile_roles())
            if len(binaries) != 3 or tuple(item.role for item in binaries) != (1, 2, 3):
                raise RuntimeError('GC role compilation did not produce all three roles')
            if _compiler_identity(target) != identity:
                raise RuntimeError('compiler identity changed while compiling role binaries')
            _BINARY_CACHE[key] = binaries
        return binaries


class _SymBufferValue(ctypes.Structure):
    """592-byte by-value symmetric peer-buffer launch argument."""
    _fields_ = (('base', ctypes.c_int64),
                ('offsets', ctypes.c_int64 * 72),
                ('rank_idx', ctypes.c_uint32))


def _sym_buffer_value(sym_buffer) -> _SymBufferValue:
    addresses = tuple(int(ptr) for ptr in sym_buffer.peer_addresses)
    rank = int(sym_buffer.rank_idx)
    if (not 1 <= len(addresses) <= 72 or not 0 <= rank < len(addresses) or
            any(ptr <= 0 or ptr >= 1 << 64 or ptr % 16 for ptr in addresses)):
        raise ValueError('invalid symmetric peer address set')
    base = int(sym_buffer.buffer.data_ptr())
    if addresses[rank] != base:
        raise ValueError('local symmetric buffer differs from rendezvous base')
    value = _SymBufferValue()
    value.base = base if base < 1 << 63 else base - (1 << 64)
    for i, address in enumerate(addresses):
        delta = address - base
        if not -(1 << 63) <= delta < (1 << 63):
            raise ValueError('symmetric peer offset exceeds signed int64')
        value.offsets[i] = delta
    value.rank_idx = rank
    if (ctypes.sizeof(value) != 592 or
            (_SymBufferValue.base.offset, _SymBufferValue.offsets.offset,
             _SymBufferValue.rank_idx.offset) != (0, 8, 584)):
        raise AssertionError('SymBuffer by-value ABI changed')
    return value


def _clean_cute_ptx(ptx: str) -> str:
    if ptx.endswith("\x00"):
        ptx = ptx[:-1]
    if "\x00" in ptx:
        raise RuntimeError('unexpected NUL inside CuTe PTX')
    return ptx


def _rewrite_value_formal(ptx: str, ordinal: int, value_bytes: int,
                          alignment: int, *, raw_param_address: bool = False) -> str:
    """Replace one audited 8B CuTe pointer formal with one value formal."""
    declaration = re.compile(
        r"(?m)^([ \t]*\.param[ \t]+\.align[ \t]+8[ \t]+\.b8[ \t]+)"
        rf"([A-Za-z0-9_.$]+_param_{ordinal})\[8\](,?)[ \t]*$")
    matches = list(declaration.finditer(ptx))
    if len(matches) != 1:
        raise RuntimeError(f"CuTe value formal {ordinal} changed")
    name = matches[0].group(2)
    uses = re.findall(r"(?<![A-Za-z0-9_.$])" + re.escape(name) +
                      r"(?![A-Za-z0-9_.$])", ptx)
    if len(uses) != 2:
        raise RuntimeError(f"CuTe value formal {ordinal} has unexpected uses")
    load = re.compile(
        r"(?m)^([ \t]*)ld\.param\.(?:u64|b64)[ \t]+(%rd[0-9]+),[ \t]*\[" +
        re.escape(name) + r"\];[ \t]*$")
    if len(list(load.finditer(ptx))) != 1:
        raise RuntimeError(f"CuTe value formal {ordinal} pointer load changed")
    ptx = declaration.sub(
        lambda m: re.sub(r"\.align[ \t]+8\b", f".align {alignment}",
                         m.group(1)) + f"{name}[{value_bytes}]{m.group(3)}",
        ptx, count=1)
    # The reference keeps by-value TensorMap addresses in param space across
    # task-phase selection. The peer value is accessed through a generic
    # address, so only the role2 maps use the raw form here.
    address_op = 'mov.b64' if raw_param_address else 'cvta.param::entry.u64'
    ptx = load.sub(
        lambda m: f"{m.group(1)}{address_op} {m.group(2)}, {name};",
        ptx, count=1)
    return ptx


def _convert_role2_map_uses(ptx: str, map_count: int,
                           sched_prefetch: bool = False, prefill_stages: int = 0, task_k_specialize: bool = False, phase_clone: int = 0) -> str:
    """Convert early prefetches and W1 output stores at PTX instruction uses.

    CuTe exposes map parameters as pointers. After the by-value formal rewrite
    those registers contain *param-space* addresses, as in the reference.
    Loader warps convert their two selected maps once per task before the K
    loop. This bridge converts only the earlier prefetches and the per-store
    W1 output map, which the reference also selects inside its elected store.
    With LL scheduler weight prefetch enabled it also converts the scheduler
    warp's fire-and-forget tensor prefetches.
    Every conversion is scalar; no elected lane executes a warp collective.

    Fail closed on changes to CuTe's generated descriptor instruction forms.
    This bridge deliberately does not depend on PTX register IDs or labels.
    """
    map_ordinals = (4, *range(7, map_count + 6))
    raw_map_regs = []
    for ordinal in map_ordinals:
        raw = re.findall(
            r"(?m)^[ \t]*mov\.b64[ \t]+(%rd[0-9]+),[ \t]*"
            r"[A-Za-z0-9_.$]+_param_" + str(ordinal) + r";[ \t]*$", ptx)
        if len(raw) != 1:
            raise RuntimeError(f"role2 raw TensorMap {ordinal} changed")
        raw_map_regs.append(raw[0])
    if len(set(raw_map_regs)) != map_count:
        raise RuntimeError('role2 TensorMap address registers alias')

    register_decl = re.compile(
        r"(?m)^([ \t]*\.reg[ \t]+\.b64[ \t]+%rd<)([0-9]+)(>;[ \t]*)$")
    declarations = list(register_decl.finditer(ptx))
    if len(declarations) != 1:
        raise RuntimeError('role2 64-bit PTX register declaration changed')
    next_reg = int(declarations[0].group(2))
    prefetch = re.compile(
        r"(?m)^([ \t]*prefetch\.tensormap[ \t]+\[)(%rd[0-9]+)"
        r"(\];[ \t]*)$")
    g2s = re.compile(
        r"(?m)^([ \t]*cp\.async\.bulk\.tensor\.(?:2d|4d)\.cta_group::2"
        r"[^\n]*?\[[^\n]*?\],[ \t]*\[)(%rd[0-9]+)"
        r"(,[ \t]*\{[^\n]+)$")
    s2g = re.compile(
        r"(?m)^([ \t]*cp\.async\.bulk\.tensor\.2d\.global\.shared"
        r"[^\n]*?\[)(%rd[0-9]+)(,[ \t]*\{[^\n]+)$")
    w2pf = re.compile(
        r"(?m)^([ \t]*cp\.async\.bulk\.prefetch\.tensor\.4d\.L2\.global"
        r"\.tile[ \t]+\[)(%rd[0-9]+)(,[ \t]*\{[^\n]+)$")
    prefetch_regs = [m.group(2) for m in prefetch.finditer(ptx)]
    if len(prefetch_regs) != map_count or set(prefetch_regs) != set(raw_map_regs):
        raise RuntimeError('role2 TensorMap prefetch set changed')
    w2pf_regs = [m.group(2) for m in w2pf.finditer(ptx)]
    # The weight-loader's b_ahead prefetch selects its map by task phase;
    # the compiler materializes that phi as one selp.b64 over raw map
    # registers, which still holds a param-space address at the use.
    selp_defs = {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(
        r"(?m)^[ \t]*selp\.b64[ \t]+(%rd[0-9]+),[ \t]*(%rd[0-9]+),"
        r"[ \t]*(%rd[0-9]+),[ \t]*%p[0-9]+;[ \t]*$", ptx)}
    def map_holding(reg: str, depth: int = 0) -> bool:
        if reg in raw_map_regs:
            return True
        if depth >= 4 or reg not in selp_defs:
            return False
        return all(map_holding(src, depth + 1) for src in selp_defs[reg])
    if sched_prefetch:
        if not w2pf_regs or not all(map_holding(r) for r in w2pf_regs):
            raise RuntimeError('role2 W2 prefetch map set changed')
    elif w2pf_regs:
        raise RuntimeError('role2 W2 prefetch survived its disabled build')
    tensor_op_count = len(re.findall(
        r"(?m)^[ \t]*cp\.async\.bulk\.tensor\.", ptx))
    g2s_count = len(list(g2s.finditer(ptx)))
    s2g_count = len(list(s2g.finditer(ptx)))
    if task_k_specialize and (map_count != 18 or sched_prefetch or prefill_stages):
        raise RuntimeError('task K specialization PTX guard requires native18maps without prefetch')
    if phase_clone and (not task_k_specialize or map_count!=18 or sched_prefetch or prefill_stages):
        raise RuntimeError('phase clone requires K-specialized18maps nativepath')
    expected_g2s = 10 if task_k_specialize else 16 + 2 * prefill_stages
    if g2s_count != expected_g2s or s2g_count < 1 or tensor_op_count != \
            g2s_count + s2g_count:
        raise RuntimeError('role2 TensorMap load/store PTX forms changed')
    selected_conversions = re.findall(
        r"(?m)^[ \t]*cvta\.param\.u64[ \t]+(%rd[0-9]+),[ \t]*"
        r"(%rd[0-9]+);[ \t]*$", ptx)
    loader_regs = {m.group(2) for m in g2s.finditer(ptx)}
    expected_loaders = 6 if prefill_stages else 4
    if (len(selected_conversions) != expected_loaders or
            len(loader_regs) != expected_loaders or
            loader_regs != {dst for dst, _ in selected_conversions} or
            len({src for _, src in selected_conversions}) != expected_loaders or
            any(src in raw_map_regs for _, src in selected_conversions)):
        raise RuntimeError('role2 loader selected-map conversions changed')
    if phase_clone and not all(map_holding(src) for _,src in selected_conversions):
        raise RuntimeError('phase clone selected maps not raw-formal derived')
    if phase_clone:
        counts=sorted(sum(m.group(2)==reg for m in g2s.finditer(ptx)) for reg in loader_regs)
        expected_counts=[1,1,4,4]
        if counts!=expected_counts:raise RuntimeError('RS phase clone TMA operand topology changed')
    source_cvta_count = len(selected_conversions)

    def converted_use(match: re.Match[str]) -> str:
        nonlocal next_reg
        prefix, raw_addr, suffix = match.groups()
        generic = f"%rd{next_reg}"
        next_reg += 1
        indent = re.match(r"[ \t]*", prefix).group(0)
        return (f"{indent}cvta.param.u64 {generic}, {raw_addr};\n"
                f"{prefix}{generic}{suffix}")

    ptx = prefetch.sub(converted_use, ptx)
    ptx = s2g.sub(converted_use, ptx)
    ptx = w2pf.sub(converted_use, ptx)
    ptx = register_decl.sub(
        lambda m: m.group(1) + str(next_reg) + m.group(3), ptx, count=1)
    if len(re.findall(r"\bcvta\.param\.u64\b", ptx)) != \
            source_cvta_count + map_count + s2g_count + len(w2pf_regs):
        raise RuntimeError('role2 TensorMap conversion count changed')
    return ptx


def _device_compile_target(device: torch.device) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) not in ((10, 0), (10, 3)):
        raise NotImplementedError('current three-role device path requires compute capability 10.0 or 10.3')
    return device_compile_target((major, minor))


def _entry_formals(ptx: str) -> list[str]:
    """Read only the launch ABI, excluding function and call-local params."""
    entries = list(re.finditer(
        r"(?m)^[ \t]*\.visible[ \t]+\.entry[ \t]+[A-Za-z0-9_.$]+\([ \t]*$",
        ptx))
    if len(entries) != 1:
        raise RuntimeError('CuTe kernel entry count changed')
    start = entries[0].end()
    closing = re.search(r"(?m)^\)[ \t]*$", ptx[start:])
    if closing is None:
        raise RuntimeError('CuTe kernel entry signature is unterminated')
    lines = [line for line in ptx[start:start + closing.start()].splitlines()
             if line.strip()]
    if not lines or any(re.fullmatch(r"[ \t]*\.param\b[^\n]*", line) is None
                        for line in lines):
        raise RuntimeError('CuTe kernel entry formals changed')
    return lines


def _order_role2_value_formals(ptx: str, map_count: int) -> str:
    """Keep ordinary scalars ahead of the configuration-selected value maps."""
    formals = _entry_formals(ptx)
    if len(formals) != map_count + 6:
        raise RuntimeError('role2 value-formal count changed')
    for index, line in enumerate(formals):
        if re.search(r"\b[A-Za-z0-9_.$]+_param_" + str(index) +
                     r"(?:\[[0-9]+\])?,?[ \t]*$", line) is None:
            raise RuntimeError('role2 value-formal order changed')
    order = (0, 1, 2, 3, 5, 6, 4, *range(7, map_count + 6))
    ordered = [formals[i].rstrip().rstrip(',') for i in order]
    original = '\n'.join(formals)
    if ptx.count(original) != 1:
        raise RuntimeError('role2 value-formal signature changed')
    return ptx.replace(original, ',\n'.join(ordered), 1)


def _assemble_role_value_params(ptx: str, role: int,
                                dump_dir: str, *, target: str,
                                use_small_tile_path: bool,
                                sched_prefetch: bool = False,
                                prefill_stages: int = 0,
                                task_k_specialize: bool = False,
                                phase_clone: int = 0,
                                ptxas_options: tuple[str, ...] = PTXAS_OPTIONS) -> tuple[str, bytes, str]:
    """Build each role with relative peer value, plus role2's value maps."""
    map_count = 22 if use_small_tile_path else 18
    if role == 2 and os.environ.get('GC_MOE_LL_STATIC_PREFILL') == '1':
        audit = Path('results/codex_ll_goal_1128/prefill_ptx')
        audit.mkdir(parents=True, exist_ok=True)
        (audit / (str(abs(hash(ptx))) + '.ptx')).write_text(ptx.rstrip('\x00'))
    ptx = _clean_cute_ptx(ptx)
    if ptx_target(ptx) != target:
        raise RuntimeError('CuTe generated a different device target')
    expected = {1: ('ptr', 'ptr', 'u32', 'u32', 'f32', 'f32'),
                2: (('ptr', 'ptr', 'u32', 'u32', 'ptr', 'f32', 'f32') +
                    ('ptr',) * (map_count - 1)),
                3: ('ptr', 'ptr', 'u32', 'u32', 'ptr', 'ptr', 'ptr',
                    'f32', 'f32')}[role]
    formals = _entry_formals(ptx)
    if len(formals) != len(expected):
        raise RuntimeError(f"role{role} CuTe parameter count changed")
    for index, (line, kind) in enumerate(zip(formals, expected)):
        form = (r"\.align[ \t]+8[ \t]+\.b8[ \t]+\S+_param_" +
                str(index) + r"\[8\]" if kind == 'ptr' else
                r"\." + kind + r"[ \t]+\S+_param_" + str(index))
        if re.search(form + r",?[ \t]*$", line) is None:
            raise RuntimeError(f"role{role} CuTe formal {index} changed")
    if 'cvta.to.param::entry.u64' not in ptx or 'ld.param.u64' not in ptx:
        raise RuntimeError(f"role{role} peer parameter load path is missing")
    ptx = _rewrite_value_formal(ptx, 1, 592, 8)
    if role == 2:
        for map_ordinal in (4, *range(7, map_count + 6)):
            ptx = _rewrite_value_formal(
                ptx, map_ordinal, 128, 128, raw_param_address=True)
        ptx = _convert_role2_map_uses(ptx, map_count, sched_prefetch, prefill_stages, task_k_specialize=task_k_specialize, phase_clone=phase_clone)
        ptx = _order_role2_value_formals(ptx, map_count)
    return assemble_ptx(ptx, dump_dir, f"role{role}_value_params",
                                target=target, ptxas_options=ptxas_options)


def _capture_key(config, sym_buffer, green_context, y, l1_weights, l2_weights,
                 shared_l1_weights, shared_l2_weights, stats,
                 nvlink_timeout_secs: int, routed_weight_linger: bool, sf_linger: int,
                 role_resources: tuple,
                 combine_resources: tuple, compiler_identity: CompilerIdentity) -> tuple:
    status, cuda_context = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cannot query CUDA context: {status}")
    layout = sym_buffer.layout
    weights = (*l1_weights, *l2_weights,
               *(shared_l1_weights or ()), *(shared_l2_weights or ()))
    return (int(cuda_context), compiler_identity, green_context.dispatch_sms,
            green_context.compute_sms,
            sym_buffer.buffer.data_ptr(),
            tuple(sym_buffer.peer_addresses), sym_buffer.rank_idx,
            sym_buffer.group.size(), sym_buffer.num_experts,
            sym_buffer.num_max_tokens_per_rank,
            config.tokens, config.block_m, config.hidden, config.intermediate,
            config.local_experts, config.shared_experts,
            config.shared_weight_gran_k, config.clamp != inf,
            config.fast_math, sym_buffer.num_topk,
            nvlink_timeout_secs,
            routed_weight_linger, sf_linger,
            stats is not None,
            role_resources, combine_resources,
            layout.nbytes, layout.ring_tokens, layout.sf_ring_tokens,
            _tensor_metadata(y),
            _tensor_metadata(stats) if stats is not None else None,
            *(item for tensor in weights
              for item in (tensor.data_ptr(), tuple(tensor.shape),
                           tuple(tensor.stride()), str(tensor.dtype))))


def _tensor_metadata(tensor: torch.Tensor) -> tuple:
    return (tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))


def _binary_key(compiler_identity: CompilerIdentity, role_kernels: tuple,
                role_resources: tuple, combine_resources: tuple,
                sym_buffer, y: torch.Tensor, weights: tuple,
                stats: torch.Tensor | None) -> tuple:
    """Identify code generation without retaining any live CUDA address.

    Every role kernel attribute is included so new constexpr or derived layout
    fields cannot silently reuse an older cubin. Tensor metadata covers the
    CuTe compile argument types; actual addresses remain in _capture_key.
    """
    key = (compiler_identity,
           tuple(tuple(sorted(vars(kernel).items())) for kernel in role_kernels),
           role_resources, combine_resources,
           sym_buffer.layout.nbytes,
           _tensor_metadata(sym_buffer.buffer), _tensor_metadata(y),
           tuple(_tensor_metadata(tensor) for tensor in weights),
           _tensor_metadata(stats) if stats is not None else None)
    return key


def _check_supported(config, sym_buffer) -> None:
    if (not 1 <= sym_buffer.group.size() <= MAX_RANKS or
            not 1 <= config.local_experts <= 512 or
            sym_buffer.group.size() * config.local_experts > 2048 or
            not 0 < sym_buffer.num_topk or
            sym_buffer.num_topk + bool(config.shared_experts) > 32 or
            config.shared_experts < 0):
        raise NotImplementedError('current CuTe device path needs 1..512 experts/rank, <=2048 total experts, topk>=1 and topk+shared slot<=32')
    if (config.hidden <= 0 or config.intermediate <= 0 or
            config.hidden % 256 != 0 or config.intermediate % 128 != 0 or
            (2 * config.intermediate) // 128 > 64 or
            config.block_m not in (16, 32, 64, 96, 128, 192, 240) or
            config.tokens < 0):
        raise NotImplementedError('current CuTe device math slice needs 2CTA H/I geometry, <=64 W1 N blocks, supported BM and nonnegative T')


def _check_ring_capacity(config, sym_buffer, compute_sms: int) -> None:
    """Recheck the full-device ring against the actual Green compute partition."""
    layout = sym_buffer.layout
    block_m = config.block_m
    if layout.ring_tokens % block_m:
        raise ValueError('GC ring capacity must contain whole M blocks')
    max_routed = (sym_buffer.num_max_tokens_per_rank * sym_buffer.group.size() *
                  min(sym_buffer.num_topk, config.local_experts))
    max_pool_blocks = ceil_div(max_routed, block_m) + config.local_experts
    live_blocks = num_max_live_pool_blocks(
        max_pool_blocks, compute_sms, config.hidden, config.intermediate)
    ring_blocks = layout.ring_tokens // block_m
    if live_blocks > ring_blocks:
        raise ValueError('GC ring capacity is insufficient for Green compute SMs')
    if layout.sf_ring_tokens < ring_blocks * align(block_m, 128):
        raise ValueError('GC SF ring capacity is insufficient for block M')


def _all_compressed_vmm_weights(weights):
    """Recognize exact live payloads owned by the explicit VMM allocator."""
    if len(weights) != 8:
        return False
    infos = [getattr(tensor, '_gc_vmm_info', None) for tensor in weights]
    if any(not isinstance(info, dict) or not isinstance(info.get('sequence'), int) or
           info.get('compression_requested') != 1 or
           info.get('compression_granted') != 1 for info in infos):
        return False
    # The allocator checked CUDA's actual grant when the owner was created.
    # Compare its live authoritative record rather than trusting tensor attrs.
    from gc_moe.common import vmm_weights
    for tensor, info in zip(weights, infos):
        owner = vmm_weights._owners.get(info.get('sequence'))
        if owner is None or not owner.mapped or owner.ptr is None:
            return False
        actual = owner.info
        if actual != info or actual.get('compression_requested') != 1 or \
                actual.get('compression_granted') != 1:
            return False
        if tensor.device.type != 'cuda' or tensor.device.index != actual['device']:
            return False
        if int(owner.ptr) != actual['ptr'] or owner.size != actual['mapped_bytes']:
            return False
        if tensor.data_ptr() != actual['ptr'] or \
                tensor.untyped_storage().data_ptr() != actual['ptr']:
            return False
        shape, strides = tuple(tensor.shape), tuple(tensor.stride())
        if len(shape) != len(strides) or any(n <= 0 for n in shape) or \
                any(stride < 0 for stride in strides):
            return False
        span = (1 + sum((n - 1) * stride for n, stride in zip(shape, strides))) * tensor.element_size()
        if span != actual['payload_bytes'] or span > actual['mapped_bytes']:
            return False
    return True


def prepare_role_binaries(config, y: torch.Tensor,
                          l1_weights: tuple[torch.Tensor, torch.Tensor],
                          l2_weights: tuple[torch.Tensor, torch.Tensor],
                          sym_buffer, shared_l1_weights=None,
                          shared_l2_weights=None, stats=None,
                          context=None, *, low_latency=False, direct_pull=False,
                          combine_early=False):
    """Encode live maps once per pointer set and compile each role once/shape."""
    _check_supported(config, sym_buffer)
    pipeline_mode = os.environ.get('GC_MOE_LL_DIRECT_PIPELINE', '1')
    if pipeline_mode not in ('0', '1'):
        raise ValueError('GC_MOE_LL_DIRECT_PIPELINE must be 0 or 1')
    direct_pipeline = low_latency and direct_pull and config.hidden >= 1024 and pipeline_mode == '1'
    small_tile_path = use_small_tile_path(config.shared_experts, config.block_m)
    map_count = 22 if small_tile_path else 18
    if config.shared_experts != sym_buffer.num_shared_experts:
        raise ValueError('configuration and symmetric-buffer shared experts disagree')
    if context is None:
        context = get_context(num_ranks=sym_buffer.group.size())
    device = sym_buffer.buffer.device
    weight_pairs = (l1_weights, l2_weights)
    if shared_l1_weights is not None:
        weight_pairs += (shared_l1_weights, shared_l2_weights)
    weights = tuple(tensor for pair in weight_pairs for tensor in pair)
    tensors = (y, *weights,
               *((stats,) if stats is not None else ()))
    if (device.type != 'cuda' or torch.cuda.current_device() != device.index or
            int(context.device) != device.index or any(tensor.device != device for tensor in tensors)):
        raise ValueError('role tensors and Green contexts must use the current CUDA device')
    _check_ring_capacity(config, sym_buffer, context.compute_sms)
    compiler_target = _device_compile_target(sym_buffer.buffer.device)
    compiler_identity = _compiler_identity(compiler_target)
    nvlink_timeout_secs = _get_gc_moe_nvlink_barrier_timeout_secs()
    routed_weight_linger = _routed_weight_linger(config, sym_buffer.num_topk)
    sf_request = os.environ.get('GC_MOE_LL_SF_LINGER', 'auto') if low_latency else '0'
    if sf_request not in ('auto', '0', '1'):
        raise ValueError('SF linger must be auto, 0, or 1')
    # Four fresh-capture confirmations support routed SF LAST at T32 only.
    # Leave payload/shared SF policy and every other tile/EP unchanged.
    sf_scope = (low_latency and not direct_pull and context.dispatch_first and
        context.compute_sms == 144 and context.dispatch_sms == 8 and
        sym_buffer.group.size() == 4 and config.hidden == 6144 and
        config.intermediate == 2048 and config.local_experts == 8 and
        config.shared_experts == 1 and sym_buffer.num_topk == 8 and
        config.tokens == 32 and config.block_m == 32 and
        all(os.environ.get(name, '0') == '0' for name in
            ('GC_MOE_LL_DENSE', 'GC_MOE_LL_STATIC_EXPERTS',
             'GC_MOE_LL_DEST_GATHER', 'GC_MOE_LL_INC_SCHED')))
    sf_linger = int(sf_scope) if sf_request == 'auto' else int(sf_request)
    if sf_linger and not sf_scope:
        raise ValueError('routed SF linger requested outside validated EP4 T32 geometry')
    dense_cohort_requested = (low_latency and not direct_pull and
        os.environ.get('GC_MOE_LL_DENSE') == '1' and
        os.environ.get('GC_MOE_LL_DENSE_SHARED_A') == '1' and
        os.environ.get('GC_MOE_LL_DENSE_COHORT') == '1')
    dispatch_override = int(os.environ.get('GC_MOE_LL_DISPATCH_WARPS', '0')) if low_latency else 0
    if dispatch_override not in (0, 8, 12, 16, 32):
        raise ValueError('dispatch warp override must be 0, 8, 12, 16, or 32')
    if low_latency:
        role_configs = tuple(get_ll_role_config(role, config.block_m,
            sym_buffer.num_experts, config.hidden, local_experts=config.local_experts,
            direct_pull=direct_pull, direct_pipeline=direct_pipeline,
            dispatch_warps=dispatch_override or (_dense_cohort_warps(config) if dense_cohort_requested else
                           16 if context.dispatch_first and config.tokens == 32 else None))
            for role in (1, 2, 3))
    else:
        role_configs = tuple(get_role_config(role, config.block_m,
                                             sym_buffer.num_experts,
                                             config.hidden,
                                             local_experts=config.local_experts)
                             for role in (1, 2, 3))
    if (low_latency and not direct_pull and
            os.environ.get('GC_MOE_LL_DENSE') == '1' and
            os.environ.get('GC_MOE_LL_DENSE_SHARED_A') == '1' and
            os.environ.get('GC_MOE_LL_DENSE_OVERLAP') == '2'):
        gather_bytes = sym_buffer.num_topk * 12 + config.hidden // 128 * 4
        dispatch = role_configs[0]
        dispatch = replace(dispatch, dynamic_smem=(dispatch.shared_layout.field_end + 15) // 16 * 16 +
                           dispatch.routing_warps * gather_bytes)
        role_configs = (dispatch, *role_configs[1:])
    role_resources = tuple((item.num_stages, item.dynamic_smem, item.threads)
                           for item in role_configs)
    role3_config = role_configs[2]
    role3_layout = role3_config.shared_layout
    combine_reusable_bytes = role3_layout.reusable_bytes
    if role3_layout.field_end > role3_config.dynamic_smem:
        raise ValueError('role3 shared storage exceeds its launch allocation')
    combine_geometry = get_combine_geometry(
        config.hidden, sym_buffer.num_topk +
        (1 if sym_buffer.num_shared_experts else 0),
        combine_reusable_bytes, role3_config.dynamic_smem)
    register_requested = os.environ.get('GC_MOE_LL_COMBINE_REGISTER', 'auto')
    if register_requested not in ('auto', '0', '1'):
        raise ValueError('GC_MOE_LL_COMBINE_REGISTER must be auto, 0 or 1')
    # Only this EP4 geometry has paired, rotated-weight performance evidence.
    register_shape = (low_latency and not direct_pull and
        os.environ.get('GC_MOE_LL_DENSE', '0') == '0' and
        os.environ.get('GC_MOE_LL_DEST_GATHER', '0') == '0' and
        sym_buffer.group.size() == 4 and
        config.hidden == 6144 and config.intermediate == 2048 and
        config.local_experts == 8 and config.shared_experts == 1 and
        sym_buffer.num_topk == 8)
    replica_register_request=os.environ.get('GC_MOE_LL_SP32_REGISTER','0')
    if replica_register_request not in ('0','1'):raise ValueError('replica register finalizer must be 0/1')
    replica_register=replica_register_request=='1'
    replica_register_scope=(low_latency and not direct_pull and
        os.environ.get('GC_MOE_LL_SP32','0')=='1' and sym_buffer.group.size()==1 and
        config.local_experts==32 and config.tokens==1 and config.block_m==16 and
        config.hidden==6144 and config.intermediate==2048 and config.shared_experts==1 and
        sym_buffer.num_topk==8 and config.shared_weight_gran_k==128 and
        compiler_target=='sm_100f' and context.dispatch_first and
        context.compute_sms==144 and context.dispatch_sms==8 and stats is None and
        all(os.environ.get(n,'0')=='0' for n in ('GC_MOE_LL_DENSE','GC_MOE_LL_DEST_GATHER',
            'GC_MOE_LL_STATIC_EXPERTS','GC_MOE_LL_INC_SCHED','GC_MOE_LL_FUSED_I')))
    if replica_register and not replica_register_scope:
        raise ValueError('replica register finalizer requires explicit SP32 single-rank E32 T1 BM16 native GLM')
    register_shape=register_shape or (replica_register and replica_register_scope)
    # The small-T extension has separate four-instance rotated-weight evidence.
    # Fresh four-instance controls support T1/T2; reuse the native register finalizer.
    small_register_scope=(register_shape and config.tokens in (1,2) and
        compiler_target=='sm_100f' and context.dispatch_first and
        context.compute_sms==144 and context.dispatch_sms==8 and
        config.shared_weight_gran_k==128 and
        all(os.environ.get(n,'0')=='0' for n in (
            'GC_MOE_LL_W2_PREFETCH','GC_MOE_LL_W1_PREFETCH','GC_MOE_LL_B_AHEAD',
            'GC_MOE_LL_W1_WARMUP','GC_MOE_LL_DENSE','GC_MOE_LL_STATIC_EXPERTS',
            'GC_MOE_LL_DEST_GATHER','GC_MOE_LL_INC_SCHED','GC_MOE_LL_FUSED_I')))
    register_supported=register_shape and (config.tokens in (4,8,16,32) or small_register_scope)
    combine_register=register_supported and (register_requested=='1' or
        (register_requested=='auto' and (config.tokens in (4,8,16,32) or
                                       small_register_scope)))
    if register_requested == '1' and not register_supported:
        raise ValueError('register combine requested outside the validated EP4 geometry')
    if combine_register:
        # One uint4 per lane bounds live registers and exposes more chunks.
        combine_geometry = (config.hidden * 2 // 512, 512, 1)
    combine_chunks, combine_chunk_bytes, _ = combine_geometry
    combine_resources = (combine_reusable_bytes, combine_chunks,
                         combine_chunk_bytes)
    key = _capture_key(config, sym_buffer, context, y, l1_weights, l2_weights,
                       shared_l1_weights, shared_l2_weights, stats,
                       nvlink_timeout_secs, routed_weight_linger, sf_linger,
                       role_resources, combine_resources,
                       compiler_identity)
    l1_group = int(os.environ.get('GC_MOE_LL_L1_GROUP', '2')) if low_latency and direct_pull else 1
    if l1_group not in (1, 2, 4, 8):
        raise ValueError('GC_MOE_LL_L1_GROUP must be 1, 2, 4 or 8')
    w2_prefetch_env = os.environ.get('GC_MOE_LL_W2_PREFETCH', '0')
    if w2_prefetch_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_W2_PREFETCH must be 0 or 1')
    # Claim-time W2 L2 prefetch measured 4-7% slower end-to-end on the GLM
    # shapes: the Linear1 phase already saturates DRAM, so the extra fetches
    # only add L2/TMA queue contention. It stays opt-in for research.
    w2_prefetch = w2_prefetch_env == '1' and low_latency
    w1_prefetch_env = os.environ.get('GC_MOE_LL_W1_PREFETCH', '0')
    if w1_prefetch_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_W1_PREFETCH must be 0 or 1')
    w1_experts_env = os.environ.get('GC_MOE_LL_W1_PREFETCH_EXPERTS', '2')
    if re.fullmatch(r"[ \t\n\v\f\r]*[+-]?[0-9]+", w1_experts_env, re.ASCII) is None \
            or int(w1_experts_env) < 0:
        raise ValueError('GC_MOE_LL_W1_PREFETCH_EXPERTS must be a nonnegative int')
    # The scheduler warp prefetches the first experts' W1 tiles before its
    # receive-count poll, filling DRAM left idle while role1 routes.
    w1_prefetch = w1_prefetch_env == '1' and low_latency
    w1_prefetch_experts = min(int(w1_experts_env), config.local_experts) \
        if w1_prefetch else 0
    # Diagnostic-only build: scheduler/producer/role1 clock64 phase stamps.
    # printf perturbs timing; never use it for A/B measurement runs.
    destination_gather = low_latency and os.environ.get('GC_MOE_LL_DEST_GATHER', '0') == '1'
    static_tail = low_latency and os.environ.get('GC_MOE_LL_STATIC_TAIL', '0') == '1'
    static_prefill = low_latency and os.environ.get('GC_MOE_LL_STATIC_PREFILL', '0') == '1'
    static_experts = low_latency and os.environ.get('GC_MOE_LL_STATIC_EXPERTS', '0') == '1'
    internal_trace = os.environ.get('GC_MOE_LL_INTERNAL_TRACE', '0') == '1'
    sched_trace = os.environ.get('GC_MOE_LL_SCHED_TRACE', '0') == '1'
    b_ahead_env = os.environ.get('GC_MOE_LL_B_AHEAD', '0')
    if b_ahead_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_B_AHEAD must be 0 or 1')
    # The weight-loader warp L2-prefetches a Linear1 task's W1 tiles beyond
    # the stage depth while warp 0 still waits the pool fill, draining the
    # DRAM window left idle between the shared stream and the routed stream.
    b_ahead = b_ahead_env == '1' and low_latency and not direct_pull
    fast_pub_env = os.environ.get('GC_MOE_LL_FAST_PUB', '1')
    if fast_pub_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_FAST_PUB must be 0 or 1')
    # The dispatch grid's cross-CTA barrier is redundant in the LL route
    # partition: each expert's owning CTA writes its source indices and
    # publishes its count, so a thread barrier carries the ordering.
    # A/B: T=4 49.5 -> 47.9 us, T=32 56.6 -> 56.1 us; default on.
    fast_pub = fast_pub_env == '1' and low_latency
    pub_merge_env = os.environ.get('GC_MOE_LL_PUB_MERGE', '1')
    if pub_merge_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_PUB_MERGE must be 0 or 1')
    # The LL count publish runs one fused pass: the owning publisher thread
    # stores its expert's count, issues its own release fence and releases
    # the sum, dropping the CTA-wide barrier and the 256-thread fence wave
    # between the two passes. A/B: T=32 56.1 -> 53.0 us, T<=16 neutral;
    # default on, requires fast_pub's owning-CTA ordering argument.
    pub_merge = pub_merge_env == '1' and low_latency and fast_pub
    w1_warmup_env = os.environ.get('GC_MOE_LL_W1_WARMUP', '0')
    if w1_warmup_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_W1_WARMUP must be 0 or 1')
    w1_warmup_k_env = os.environ.get('GC_MOE_LL_W1_WARMUP_K', 'auto')
    if w1_warmup_k_env == 'auto':
        # Two-calibration result: with L2-warm weights (weight-rotations 0)
        # the pre-first-task window is idle and K=8 wins -1.0 to -1.8 us
        # across T, but the benchmark's official cold-L2 calibration
        # (weight-rotations 3) has the shared-expert W1 stream saturating
        # DRAM through that window, so the same K=8 loses +0.8 to +1.6 us
        # and K<=4 is noise-neutral. Default off; keep the switch and the
        # auto depth for deployments whose weights stay L2-resident.
        w1_warmup_k = 2 if config.tokens >= 32 else 8
    elif re.fullmatch(r"[ \t\n\v\f\r]*[+-]?[0-9]+", w1_warmup_k_env, re.ASCII) is not None \
            and int(w1_warmup_k_env) >= 1:
        w1_warmup_k = int(w1_warmup_k_env)
    else:
        raise ValueError('GC_MOE_LL_W1_WARMUP_K must be a positive int or auto')
    # Every compute CTA's weight-loader warp L2-prefetches the leading
    # K tiles of every local expert's routed W1 n-blocks before the first
    # scheduled task arrives, draining the DRAM window dispatch leaves
    # idle. Unlike the scheduler-side w1_prefetch it cannot delay task
    # publication, and its bounded k-major budget keeps the first task's
    # TMA queue free. Cold-L2 A/B is noise-neutral, so default off.
    w1_warmup = w1_warmup_env == '1' and low_latency and not direct_pull
    w1_warmup_k = min(w1_warmup_k, config.hidden // 128) \
        if w1_warmup else 0
    inc_sched_env = os.environ.get('GC_MOE_LL_INC_SCHED', '0')
    if inc_sched_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_INC_SCHED must be 0 or 1')
    # The scheduler publishes the routed L1 task prefix as soon as a
    # prefix of experts has its receive-count quorum, instead of idling
    # until every expert quorums. Speculative claims that outrun the
    # prefix wait as pending and are flushed once the final counts land.
    inc_sched = inc_sched_env == '1' and low_latency and not direct_pull
    pub_nosync_env = os.environ.get('GC_MOE_LL_PUB_NOSYNC', '0')
    if pub_nosync_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_PUB_NOSYNC must be 0 or 1')
    # Drop the post-publish CTA barrier in the fused LL publish path: the
    # publishers write only remote signals and every warp polls counters
    # that remote ranks fill, so non-publishing warps can start polling
    # before warp 0's system fence completes.
    pub_nosync = pub_nosync_env == '1' and low_latency and fast_pub \
        and pub_merge
    dense_env = os.environ.get('GC_MOE_LL_DENSE', '0')
    if dense_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_DENSE must be 0 or 1')
    # Dense dispatch replaces the LL route/count/pull chain with a static
    # all-gather: every local expert consumes every global token, the
    # scheduler publishes routed tasks immediately, and combine metadata
    # carries a sentinel the L2 epilogue skips for unmatched rows. The
    # local routed-compute redundancy (up to num_ranks x) only pays off
    # for small T, so it stays opt-in per shape.
    dense = dense_env == '1' and low_latency and not direct_pull
    dense_shared_a_env = os.environ.get('GC_MOE_LL_DENSE_SHARED_A', '0')
    if dense_shared_a_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_DENSE_SHARED_A must be 0 or 1')
    dense_shared_a = dense and dense_shared_a_env == '1'
    dense_overlap_env = os.environ.get('GC_MOE_LL_DENSE_OVERLAP', '0')
    if dense_overlap_env not in ('0', '1', '2'):
        raise ValueError('GC_MOE_LL_DENSE_OVERLAP must be 0, 1 or 2')
    dense_overlap = dense_shared_a and dense_overlap_env != '0'
    dense_bulk = dense_shared_a and dense_overlap_env == '2'
    dense_cohort_env = os.environ.get('GC_MOE_LL_DENSE_COHORT', '0')
    if dense_cohort_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_DENSE_COHORT must be 0 or 1')
    dense_cohort = dense_shared_a and dense_cohort_env == '1'
    dense_ack_env = os.environ.get('GC_MOE_LL_DENSE_ACK', '0')
    if dense_ack_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_DENSE_ACK must be 0 or 1')
    dense_ack = dense_shared_a and dense_ack_env == '1'
    if combine_register and (dense or destination_gather):
        raise ValueError('register combine requires the normal LL protocol')
    reg_scatter_env = os.environ.get('GC_MOE_LL_W2_REG_SCATTER', '0')
    if reg_scatter_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_W2_REG_SCATTER must be 0 or 1')
    reg_scatter = low_latency and reg_scatter_env == '1'
    no_reuse_requested = os.environ.get('GC_MOE_LL_NO_RING_REUSE', 'auto')
    if no_reuse_requested not in ('auto', '0', '1'):
        raise ValueError('GC_MOE_LL_NO_RING_REUSE must be auto, 0 or 1')
    pool_bound = ceil_div(sym_buffer.group.size() * config.tokens * sym_buffer.num_topk,
                          config.block_m) + config.local_experts
    # Repeated four-weight-set crossover tests support only this geometry.
    # Other T/EP values retain the original protocol, even when the pool fits.
    no_reuse_auto = (low_latency and not direct_pull and not dense and
                    not static_experts and not destination_gather and
                    sym_buffer.group.size() == 4 and config.tokens == 8 and
                    config.hidden == 6144 and config.intermediate == 2048 and
                    config.local_experts == 8 and config.shared_experts == 1 and
                    sym_buffer.num_topk == 8 and
                    pool_bound <= sym_buffer.layout.ring_tokens // config.block_m)
    no_ring_reuse = low_latency and (no_reuse_requested == '1' or
                                     (no_reuse_requested == 'auto' and no_reuse_auto))
    if no_ring_reuse:
        if direct_pull or dense or static_experts or destination_gather or pool_bound > sym_buffer.layout.ring_tokens // config.block_m:
            raise ValueError('no-ring-reuse requires normal LL and full pool capacity')
    task_k_request=os.environ.get('GC_MOE_LL_TASK_K_SPECIALIZE','auto')
    if task_k_request not in ('auto','0','1'):raise ValueError('task K specialization must be auto,0,1')
    task_k_scope=(low_latency and not direct_pull and compiler_target=='sm_100f' and context.dispatch_first and
        context.compute_sms==144 and context.dispatch_sms==8 and sym_buffer.group.size()==4 and
        config.hidden==6144 and config.intermediate==2048 and config.local_experts==8 and config.shared_weight_gran_k==128 and
        config.shared_experts==1 and sym_buffer.num_topk==8 and config.tokens in (1,2,4,8,16,32) and
        not (w1_prefetch or w2_prefetch or b_ahead or w1_warmup) and
        all(os.environ.get(n,'0')=='0' for n in ('GC_MOE_LL_DENSE','GC_MOE_LL_STATIC_EXPERTS','GC_MOE_LL_DEST_GATHER','GC_MOE_LL_INC_SCHED','GC_MOE_LL_FUSED_I')))
    replica_request=os.environ.get('GC_MOE_LL_SP32','0')
    if replica_request not in ('0','1'):raise ValueError('replicated E32 specialization must be 0/1')
    replica_sp32=replica_request=='1'
    replica_scope=(low_latency and not direct_pull and compiler_target=='sm_100f' and context.dispatch_first and
        context.compute_sms==144 and context.dispatch_sms==8 and sym_buffer.group.size()==1 and
        config.hidden==6144 and config.intermediate==2048 and config.local_experts==32 and config.shared_weight_gran_k==128 and
        config.shared_experts==1 and sym_buffer.num_topk==8 and config.tokens==1 and config.block_m==16 and stats is None and
        not (w1_prefetch or w2_prefetch or b_ahead or w1_warmup or static_prefill or static_experts or inc_sched or dense or destination_gather or sched_trace or internal_trace) and
        all(os.environ.get(n,'0')=='0' for n in ('GC_MOE_LL_DENSE','GC_MOE_LL_STATIC_EXPERTS','GC_MOE_LL_DEST_GATHER','GC_MOE_LL_INC_SCHED','GC_MOE_LL_FUSED_I')))
    if replica_sp32 and not replica_scope:raise ValueError('replicated specialization requires native single-rank E32 T1 BM16 GLM')
    task_k_scope=task_k_scope or (replica_sp32 and replica_scope)
    # Four-instance121window forward/reverse controls replicated the gain;
    # preserve the full32B task handoff and derive only its known K value.
    task_k_specialize=(task_k_scope and config.tokens in (1,2,4,8,16,32)) if task_k_request=='auto' else task_k_request=='1'
    if task_k_specialize and not task_k_scope:
        raise ValueError('task K specialization requires validated native EP4 GLM geometry')
    phase_request=os.environ.get('GC_MOE_LL_PHASE_CLONE','auto')
    if phase_request not in ('auto','0','2'):
        raise ValueError('MMA phase specialization must be auto, 0 or 2')
    phase_scope=(task_k_scope and task_k_specialize and stats is None and
        not (static_prefill or static_experts or inc_sched or dense or destination_gather or sched_trace or internal_trace))
    # Two independent four-instance cohorts, native and compressible allocations,
    # with fresh reversed captures reproduced the routed/shared MMA split.
    phase_clone=(2 if phase_scope else 0) if phase_request=='auto' else int(phase_request)
    if phase_clone and not phase_scope:
        raise ValueError('MMA phase specialization requires native K-specialized EP4 GLM')
    dispatch_grid_request=os.environ.get('GC_MOE_LL_D_GRID','auto')
    if dispatch_grid_request not in ('auto','0','1','2','4','8'):
        raise ValueError('dispatch grid must be auto/0/1/2/4/8')
    # Independent four-weight-set native/VMM crossover cohorts support T2 only.
    # Preserve the validated compute/finalize context and every other T's D.
    dispatch_grid_requested=(4 if phase_scope and phase_clone==2 and config.tokens==2 else 0) if dispatch_grid_request=='auto' else int(dispatch_grid_request)
    if dispatch_grid_requested and not (phase_scope and phase_clone==2):
        raise ValueError('dispatch grid requires native K-specialized EP4 GLM')
    dispatch_mask=int(os.environ.get('GC_MOE_LL_D_GRID_RANK_MASK','15'))
    if not 0<=dispatch_mask<=15:raise ValueError('dispatch rankmask must be 0..15')
    dispatch_grid=(dispatch_grid_requested or context.dispatch_sms) if (dispatch_mask & (1<<sym_buffer.rank_idx)) else context.dispatch_sms
    if dispatch_grid_requested and config.local_experts % dispatch_grid:raise ValueError('dispatch grid must divide local experts')
    compute_grid_request=os.environ.get('GC_MOE_LL_C_GRID','auto')
    if compute_grid_request not in ('auto','0','140','144'):
        raise ValueError('C grid must be auto/0/140/144')
    # Independent position-balanced capture pairs support T8 compressed storage.
    # Ordinary weights and every other token count retain the native C grid.
    compute_compressed_scope=(phase_scope and phase_clone==2 and config.tokens==8 and
                              _all_compressed_vmm_weights(weights))
    compute_grid_requested=(140 if compute_compressed_scope else 0) if compute_grid_request=='auto' else int(compute_grid_request)
    if compute_grid_requested and not (phase_scope and phase_clone==2):
        raise ValueError('C grid requires native K-specialized EP4 GLM')
    compute_grid=compute_grid_requested or context.compute_sms
    if combine_early and not (phase_scope and combine_register and context.finalize_first):
        raise ValueError('early combine requires native EP4 register combine and early admission')
    _check_ring_capacity(config,sym_buffer,compute_grid)
    # Four forward/reverse captures reproduced a small T32 finalize gain.
    # Keep every other shape and early-combine policy unchanged; 0 is an
    # opt-out for paired regression measurements.
    lean_finalize = (phase_scope and phase_clone == 2 and config.tokens == config.block_m == 32 and
                     compute_grid == 144 and dispatch_grid == 8 and
                     combine_geometry == (24, 512, 1) and combine_register and
                     not context.finalize_first and not combine_early and
                     os.environ.get('GC_MOE_LL_LEAN_FINALIZE', '1') == '1')
    key = (key, lean_finalize, combine_early, replica_register, replica_sp32, compute_grid_request,compute_compressed_scope,compute_grid_requested,compute_grid,dispatch_grid_request,dispatch_grid_requested, dispatch_mask,dispatch_grid, phase_clone, task_k_specialize, low_latency, direct_pull, no_ring_reuse, combine_register, l1_group, direct_pipeline,
           context.dispatch_first, context.finalize_first, w2_prefetch,
           w1_prefetch, w1_prefetch_experts, sched_trace, b_ahead, fast_pub,
           pub_merge, w1_warmup, w1_warmup_k, inc_sched, pub_nosync, dense, dense_shared_a, dense_overlap, dense_bulk, dense_cohort, dense_ack, internal_trace, reg_scatter, static_experts, static_prefill, static_tail, destination_gather)
    prepared = _CACHE.get(key)
    if prepared is None:
        with COMPILE_LOCK:
            prepared = _CACHE.get(key)
            if prepared is None:
                layout = sym_buffer.layout
                tma_plan = build_gc_tma_plan(role_configs[1], sym_buffer,
                                             l1_weights, l2_weights,
                                             shared_l1_weights, shared_l2_weights,
                                             config.shared_weight_gran_k)
                payloads = []
                for i, spec in enumerate(tma_plan.ordered()):
                    descriptor = spec.encode()
                    payload = ctypes.string_at(descriptor.getPtr(), 128)
                    if len(payload) != 128:
                        raise RuntimeError(f"TensorMap {i} is not 128 bytes")
                    payloads.append(payload)
                if len(payloads) != map_count:
                    raise RuntimeError('GC role2 TensorMap count disagrees with its configuration')
                maps = b"".join(payloads)
                role_kernels = []
                for index, role in enumerate((1, 2, 3)):
                    role_kernel = GCMoERoleKernel(
                        role, dispatch_grid if role==1 else context.dispatch_sms, compute_grid if role==2 else context.compute_sms,
                        config.block_m, config.hidden, config.intermediate,
                        config.tokens, sym_buffer.group.size(), config.local_experts,
                        config.shared_experts,
                        sym_buffer.num_max_tokens_per_rank,
                        finalize_output=role == 3,
                        ring_tokens=layout.ring_tokens,
                        sf_ring_tokens=layout.sf_ring_tokens,
                        topk=sym_buffer.num_topk,
                        shared_weight_gran_k=config.shared_weight_gran_k,
                        # Only the clamp-presence flag specializes the binary. The
                        # actual FP32 value is a kernel argument on every replay.
                        activation_clamp=0.0 if config.clamp != inf else inf,
                        fast_math=config.fast_math,
                        has_stats=stats is not None,
                        nvlink_timeout_secs=nvlink_timeout_secs,
                        routed_weight_linger=routed_weight_linger, sf_linger=sf_linger, task_k_specialize=task_k_specialize and role!=1, phase_clone=phase_clone,
                        low_latency=low_latency, direct_pull=direct_pull, no_ring_reuse=no_ring_reuse, l1_group=l1_group,
                        direct_pipeline=direct_pipeline, dispatch_first=context.dispatch_first,
                        w2_prefetch=w2_prefetch, w1_prefetch=w1_prefetch,
                        w1_prefetch_experts=w1_prefetch_experts,
                        sched_trace=sched_trace, b_ahead=b_ahead,
                        fast_pub=fast_pub, pub_merge=pub_merge, combine_register=combine_register and (not replica_register or role==3), w2_reg_scatter=reg_scatter, static_experts=static_experts, static_prefill=static_prefill, static_tail=static_tail, destination_gather=destination_gather,
                        w1_warmup=w1_warmup, w1_warmup_k=w1_warmup_k,
                        sched_incremental=inc_sched,
                        pub_nosync=pub_nosync,
                        dense=dense, dense_shared_a=dense_shared_a, dense_overlap=dense_overlap, dense_bulk=dense_bulk, dense_cohort=dense_cohort, dense_ack=dense_ack, internal_trace=internal_trace,
                        role_config=role_configs[index], lean_finalize=lean_finalize and role==3, rank_early=combine_early and role==3, replica_sp32=replica_sp32 and task_k_specialize and role!=1, c_grid_experiment=role==2 and compute_grid!=context.compute_sms,
                        combine_geometry=combine_geometry if role == 3 else None)
                    role_kernels.append(role_kernel)
                binary_key = _binary_key(
                    compiler_identity, tuple(role_kernels), role_resources,
                    combine_resources, sym_buffer, y, weights, stats)
                def compile_roles():
                    signal_view = from_dlpack(sym_buffer.buffer.view(torch.int32))
                    peer_view = from_dlpack(sym_buffer.buffer.view(torch.int64).flatten()[:74])
                    # These views supply CuTe's pointer type/shape only. Every
                    # TensorMap pointer load becomes a host-supplied value param.
                    map_storage = sym_buffer.buffer.view(torch.uint8).flatten()
                    map_views = tuple(from_dlpack(map_storage[i * 128:(i + 1) * 128])
                                      for i in range(map_count))
                    role3_map_view = from_dlpack(map_storage[:2304])
                    y_view = from_dlpack(y)
                    stats_view = from_dlpack(stats) if stats is not None else signal_view
                    rank_view, token_view = Uint32(0), Uint32(0)
                    clamp_view, alpha_view = Float32(0.0), Float32(1.0)
                    compiled_binaries = []
                    for index, (role, role_kernel) in enumerate(zip((1, 2, 3), role_kernels)):
                        compile_args = ((signal_view, peer_view, rank_view, token_view,
                                         map_views[0], None, None,
                                         clamp_view, alpha_view, *map_views[1:])
                                        if role == 2 else
                                        (signal_view, peer_view, rank_view, token_view,
                                         role3_map_view, y_view, stats_view,
                                         clamp_view, alpha_view)
                                        if role == 3 else
                                        (signal_view, peer_view, rank_view, token_view,
                                         None, None, None,
                                         clamp_view, alpha_view))
                        cubin = compile_kernel(
                            role_kernel, compile_args, compiler_identity,
                            lambda ptx, dump_dir: _assemble_role_value_params(
                                ptx, role, dump_dir, target=compiler_target,
                                use_small_tile_path=small_tile_path,
                                sched_prefetch=w1_prefetch or w2_prefetch or b_ahead or w1_warmup,
                                prefill_stages=role_kernel.math_stages if static_prefill and role == 2 else 0,
                                task_k_specialize=task_k_specialize and role == 2,
                                phase_clone=phase_clone if role == 2 else 0,
                                ptxas_options=compiler_identity.ptxas_options))
                        role_config = role_configs[index]
                        compiled_binaries.append(RoleBinary(
                            role, cubin, 0 if lean_finalize and role==3 else role_kernel.smem_bytes if destination_gather and role == 1 else role_config.dynamic_smem,
                            role_config.threads,
                            dispatch_grid if role == 1 else
                            compute_grid if role == 2 else
                            role_kernel.finalize_sms))
                    return compiled_binaries

                binaries = _get_or_compile_binaries(
                    binary_key, compiler_identity, compiler_target, compile_roles)
                prepared = _Prepared(maps, binaries, weights)
                if _compiler_identity(compiler_target) != compiler_identity:
                    raise RuntimeError('compiler identity changed while preparing role binaries')
                _CACHE[key] = prepared
    if len(prepared.maps) != map_count * 128:
        raise RuntimeError('cached TensorMap payload disagrees with its configuration')
    signal_arg = ctypes.c_void_p(sym_buffer.buffer.data_ptr())
    peer_arg = _sym_buffer_value(sym_buffer)
    rank_arg = ctypes.c_uint32(sym_buffer.rank_idx)
    token_arg = ctypes.c_uint32(config.tokens)
    clamp_arg = ctypes.c_float(config.clamp)
    alpha_arg = ctypes.c_float(config.alpha)
    map_args = tuple((ctypes.c_uint8 * 128).from_buffer_copy(
        prepared.maps[i * 128:(i + 1) * 128]) for i in range(map_count))
    # Role3 retains its original 8-byte unused CuTe pointer formal. Role2
    # carries the configuration-selected 128-byte descriptor values.
    role3_map_arg = ctypes.c_void_p(sym_buffer.buffer.data_ptr())
    y_arg = ctypes.c_void_p(y.data_ptr())
    stats_arg = ctypes.c_void_p(stats.data_ptr() if stats is not None else
                               sym_buffer.buffer.data_ptr())
    arguments = ((signal_arg, peer_arg, rank_arg, token_arg,
                  clamp_arg, alpha_arg),
                 (signal_arg, peer_arg, rank_arg, token_arg,
                  clamp_arg, alpha_arg, *map_args),
                 (signal_arg, peer_arg, rank_arg, token_arg, role3_map_arg,
                  y_arg, stats_arg, clamp_arg, alpha_arg))
    return list(prepared.binaries), arguments

def launch_gc_moe(config, y, l1_weights, l2_weights, sym_buffer,
                  shared_l1_weights, shared_l2_weights, stats) -> None:
    context = get_context(num_ranks=sym_buffer.group.size())
    binaries, arguments = prepare_role_binaries(
        config, y, l1_weights, l2_weights, sym_buffer,
        shared_l1_weights, shared_l2_weights, stats, context)
    context.launch(binaries, arguments)


def _dense_cohort_warps(config):
    value = os.environ.get('GC_MOE_LL_DENSE_COHORT_WARPS', '32')
    if value not in ('8', '16', '32'):
        raise ValueError('GC_MOE_LL_DENSE_COHORT_WARPS must be 8, 16 or 32')
    return min(config.block_m, int(value))


def launch_gc_moe_ll(config, y, l1_weights, l2_weights, sym_buffer,
                     shared_l1_weights, shared_l2_weights, stats, *, direct_pull=True):
    if os.environ.get('GC_MOE_LL_FUSED_I', '0') == '1':
        if direct_pull:
            raise ValueError('fused I uses the standard dispatch input path')
        from .sm100_gc_moe_fused_i import launch_fused_i
        return launch_fused_i(config,y,l1_weights,l2_weights,sym_buffer,shared_l1_weights,shared_l2_weights,stats)
    if os.environ.get('GC_MOE_LL_SINGLE_KERNEL', '0') == '1':
        if direct_pull:
            raise ValueError('single-launch experiment uses normal dispatch inputs')
        from .sm100_gc_moe_single import launch_single
        return launch_single(config, y, l1_weights, l2_weights, sym_buffer,
                             shared_l1_weights, shared_l2_weights, stats)
    route_grid = 1 if direct_pull else next(
        n for n in (8, 4, 2, 1) if config.local_experts % n == 0)
    if (not direct_pull and os.environ.get('GC_MOE_LL_DENSE') == '1' and
            os.environ.get('GC_MOE_LL_DENSE_SHARED_A') == '1' and
            os.environ.get('GC_MOE_LL_DENSE_COHORT') == '1'):
        route_grid = max(1, ceil_div(sym_buffer.group.size() * config.tokens,
                                     _dense_cohort_warps(config)))
    tuning = os.environ.get('GC_MOE_LL_TUNING', '1')
    if tuning not in ('0', '1'):
        raise ValueError('GC_MOE_LL_TUNING must be 0 or 1')
    # Measured GLM decode geometry; other shapes/direct-pull retain their
    # existing launch policy. Disable for controlled legacy-LL comparisons.
    dispatch_first = (tuning == '1' and not direct_pull and
                      config.hidden == 6144 and config.intermediate == 2048 and
                      (config.local_experts == 8 or (os.environ.get('GC_MOE_LL_SP32','0')=='1' and sym_buffer.group.size()==1 and config.local_experts==32 and config.tokens==1)) and sym_buffer.num_topk == 8 and
                      config.shared_experts == 1 and 0 < config.tokens <= 32)
    # Defaults verified with external events around each target forward.
    # Keep experimental geometries and VMM allocations on their existing path.
    overlap_scope = (dispatch_first and stats is None and sym_buffer.group.size()==4 and
        config.local_experts==8 and config.intermediate==2048 and config.shared_weight_gran_k==128 and
        config.tokens in (1,2,4,8,16,32) and config.block_m==(32 if config.tokens==32 else 16) and
        shared_l1_weights is not None and shared_l2_weights is not None and
        not any(getattr(t,'_gc_vmm_info',None) is not None for pair in
                (l1_weights,l2_weights,shared_l1_weights,shared_l2_weights) for t in pair) and
        all(os.environ.get(n,'0')=='0' for n in ('GC_MOE_LL_USE_GREEN','GC_MOE_LL_DENSE',
            'GC_MOE_LL_STATIC_EXPERTS','GC_MOE_LL_STATIC_PREFILL','GC_MOE_LL_DEST_GATHER',
            'GC_MOE_LL_INC_SCHED','GC_MOE_LL_INTERNAL_TRACE','GC_MOE_LL_SCHED_TRACE',
            'GC_MOE_LL_W1_PREFETCH','GC_MOE_LL_W2_PREFETCH','GC_MOE_LL_W1_WARMUP')) and
        os.environ.get('GC_MOE_LL_TASK_K_SPECIALIZE','auto') in ('auto','1') and
        os.environ.get('GC_MOE_LL_PHASE_CLONE','auto') in ('auto','2') and
        os.environ.get('GC_MOE_LL_COMBINE_REGISTER','auto') in ('auto','1') and
        os.environ.get('GC_MOE_LL_C_GRID','auto') in ('auto','0','144'))
    combine_env = os.environ.get('GC_MOE_LL_COMBINE_EARLY',
        '1' if overlap_scope and config.tokens in (1,2) else '0')
    if combine_env not in ('0','1'):
        raise ValueError('GC_MOE_LL_COMBINE_EARLY must be 0 or 1')
    finalize_default = (overlap_scope and config.tokens in (4,8,16)) or combine_env == '1'
    finalize_env = os.environ.get('GC_MOE_LL_FINALIZE_FIRST', '1' if finalize_default else '0')
    if finalize_env not in ('0', '1'):
        raise ValueError('GC_MOE_LL_FINALIZE_FIRST must be 0 or 1')
    finalize_first = finalize_env == '1' and not direct_pull
    context = get_context(num_ranks=sym_buffer.group.size(), low_latency=True,
                          ll_dispatch_sms=route_grid, ll_dispatch_first=dispatch_first,
                          ll_finalize_first=finalize_first)
    binaries, arguments = prepare_role_binaries(
        config, y, l1_weights, l2_weights, sym_buffer,
        shared_l1_weights, shared_l2_weights, stats, context,
        low_latency=True, direct_pull=direct_pull,
        combine_early=combine_env == '1' and finalize_first)
    context.launch(binaries, arguments)
