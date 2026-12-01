"""Experimental launch adapter; the ordinary LL route remains the control."""
import ctypes
import hashlib
import os
from math import inf
from pathlib import Path
import re
import torch
from cutlass import Float32, Uint32
from cutlass.cute.runtime import from_dlpack
from ...impls.sm100_fp8_fp4_gc_moe import GCMoERoleKernel
from ...impls.sm100_fp8_fp4_gc_moe_single import GCMoESingleKernel
from ...impls.sm100_fp8_fp4_gc_moe_split import GCMoESplitKernel
from ...runtime.gc_moe import RoleBinary, get_context
from ...runtime.jit import COMPILE_LOCK, compile_kernel, compiler_identity, assemble_ptx, ptx_target
from ..heuristics.gc_moe import get_ll_role_config, get_combine_geometry
from . import sm100_fp8_fp4_gc_moe as ref

_CACHE = {}
_BINARY_CACHE = {}


def _assemble(ptx, dump_dir, identity, small, finalize_only=False):
    dump = Path('results/codex_ll_goal_1128/single_ptx')
    dump.mkdir(parents=True, exist_ok=True)
    (dump / (hashlib.sha256(ptx.encode()).hexdigest()[:20] + '.ptx')).write_text(ptx)
    count = 22 if small else 18
    ptx = ref._clean_cute_ptx(ptx)
    if ptx_target(ptx) != identity.target:
        raise RuntimeError('single worker target differs from compiler identity')
    formals = ref._entry_formals(ptx)
    expected = ('ptr', 'ptr', 'u32', 'u32', 'ptr', 'f32', 'f32') + ('ptr',) * (count - 1) + ('ptr', 'ptr')
    if len(formals) != len(expected):
        raise RuntimeError(f'single worker formal count {len(formals)} != {len(expected)}')
    for i, (line, kind) in enumerate(zip(formals, expected)):
        pattern = (r'\.align\s+8\s+\.b8\s+\S+_param_' + str(i) + r'\[8\]'
                   if kind == 'ptr' else r'\.' + kind + r'\s+\S+_param_' + str(i))
        if not re.search(pattern + r',?\s*$', line):
            raise RuntimeError(f'single worker formal {i} changed')
    ptx = ref._rewrite_value_formal(ptx, 1, 592, 8)
    for i in (4, *range(7, count + 6)):
        if finalize_only:
            # Combine has no tensor-map instructions. Preserve the common
            # by-value ABI, but require these pointer formals to be unused.
            declaration = re.compile(r"(?m)^([ \t]*\.param[ \t]+)\.align[ \t]+8[ \t]+\.b8[ \t]+([A-Za-z0-9_.$]+_param_" + str(i) + r")\[8\](,?)[ \t]*$")
            matches = list(declaration.finditer(ptx))
            if len(matches) != 1:
                raise RuntimeError('combine unused-map declaration changed')
            name = matches[0].group(2)
            if len(re.findall(r"(?<![A-Za-z0-9_.$])" + re.escape(name) + r"(?![A-Za-z0-9_.$])", ptx)) != 1:
                raise RuntimeError('combine unexpectedly uses a TensorMap')
            ptx = declaration.sub(lambda m: m.group(1) + '.align 128 .b8 ' + name + '[128]' + m.group(3), ptx, count=1)
        else:
            ptx = ref._rewrite_value_formal(ptx, i, 128, 128, raw_param_address=True)
    if finalize_only:
        if 'cp.async.bulk.tensor.' in ptx:
            raise RuntimeError('combine unexpectedly contains tensor operations')
    else:
        ptx = ref._convert_role2_map_uses(ptx, count)
    formals = ref._entry_formals(ptx)
    order = (0, 1, 2, 3, 5, 6, count + 6, count + 7, 4, *range(7, count + 6))
    ptx = ptx.replace('\n'.join(formals), ',\n'.join(formals[i].rstrip().rstrip(',') for i in order), 1)
    return assemble_ptx(ptx, dump_dir, 'single_value_params', target=identity.target,
                        ptxas_options=identity.ptxas_options)


def launch_single(config, y, l1_weights, l2_weights, sym_buffer,
                  shared_l1_weights, shared_l2_weights, stats):
    if (config.hidden, config.intermediate, config.local_experts, config.shared_experts,
            sym_buffer.num_topk) != (6144, 2048, 8, 1, 8) or not 0 <= config.tokens <= 32:
        raise ValueError('single-launch experiment currently supports the GLM decode geometry only')
    context = get_context(num_ranks=sym_buffer.group.size(), low_latency=True,
                          ll_dispatch_sms=8, ll_dispatch_first=True)
    device = sym_buffer.buffer.device
    if device.index != torch.cuda.current_device():
        raise ValueError('single worker must use the current CUDA device')
    tensors = (y, *l1_weights, *l2_weights, *shared_l1_weights, *shared_l2_weights, *((stats,) if stats is not None else ()))
    if any(t.device != device for t in tensors):
        raise ValueError('single worker tensors must share the current CUDA device')
    grid = torch.cuda.get_device_properties(device).multi_processor_count // 2 * 2
    split_finalize = os.environ.get('GC_MOE_LL_SINGLE_SPLIT_FINALIZE', '0') == '1'
    join_dispatch = not split_finalize and os.environ.get("GC_MOE_LL_SINGLE_JOIN_DISPATCH", "1") == "1"
    math_grid = grid if join_dispatch else grid - 8
    ref._check_supported(config, sym_buffer)
    ref._check_ring_capacity(config, sym_buffer, grid)
    configs = tuple(get_ll_role_config(role, config.block_m, sym_buffer.num_experts,
        config.hidden, local_experts=config.local_experts, direct_pull=False,
        dispatch_warps=12) for role in (1, 2, 3))
    geom = get_combine_geometry(config.hidden, sym_buffer.num_topk + 1,
        configs[2].shared_layout.reusable_bytes, configs[2].dynamic_smem)
    target = ref._device_compile_target(device)
    identity = compiler_identity(target, GCMoESingleKernel.__call__,
                                 Path(__file__).resolve().parents[2], 'gc_moe_single')
    timeout = ref._get_gc_moe_nvlink_barrier_timeout_secs()
    linger = ref._routed_weight_linger(config, sym_buffer.num_topk)
    resources = tuple((x.num_stages, x.dynamic_smem, x.threads) for x in configs)
    trace = os.environ.get('GC_MOE_LL_INTERNAL_TRACE', '0') == '1'
    key = (grid, math_grid, trace, split_finalize, ref._capture_key(config, sym_buffer, context, y, l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights, stats, timeout, linger, resources, geom, identity))
    prepared = _CACHE.get(key)
    if prepared is None:
        with COMPILE_LOCK:
            prepared = _CACHE.get(key)
            if prepared is None:
                plan = ref.build_gc_tma_plan(configs[1], sym_buffer, l1_weights, l2_weights,
                    shared_l1_weights, shared_l2_weights, config.shared_weight_gran_k)
                payloads = tuple(ctypes.string_at(spec.encode().getPtr(), 128) for spec in plan.ordered())
                workers = []
                for i, role in enumerate((1, 2, 3)):
                    workers.append(GCMoERoleKernel(role, 8, math_grid, config.block_m,
                        config.hidden, config.intermediate, config.tokens, sym_buffer.group.size(),
                        config.local_experts, config.shared_experts, sym_buffer.num_max_tokens_per_rank,
                        finalize_output=role == 3, ring_tokens=sym_buffer.layout.ring_tokens,
                        sf_ring_tokens=sym_buffer.layout.sf_ring_tokens, topk=sym_buffer.num_topk,
                        shared_weight_gran_k=config.shared_weight_gran_k,
                        activation_clamp=0.0 if config.clamp != inf else inf,
                        fast_math=config.fast_math, has_stats=stats is not None,
                        nvlink_timeout_secs=timeout, routed_weight_linger=linger,
                        low_latency=True, direct_pull=False, dispatch_first=True,
                        fast_pub=True, pub_merge=True, internal_trace=trace, role_config=configs[i],
                        combine_geometry=geom if role == 3 else None))
                workers[2].finalize_sms = (workers[2].finalize_sms + 1) // 2 * 2
                modules = (GCMoESplitKernel(*workers, physical_grid=grid),
                           GCMoESplitKernel(*workers, physical_grid=grid, finalize_only=True)) if split_finalize else (
                           GCMoESingleKernel(*workers, physical_grid=grid),)
                weights = tuple(t for pair in (l1_weights, l2_weights, shared_l1_weights, shared_l2_weights) for t in pair)
                code_key = (grid, split_finalize, ref._binary_key(identity, tuple(workers), resources,
                    geom, sym_buffer, y, weights, stats))
                binaries = _BINARY_CACHE.get(code_key)
                if binaries is None:
                    raw = sym_buffer.buffer
                    map_views = tuple(from_dlpack(raw[i * 128:(i + 1) * 128]) for i in range(len(payloads)))
                    args = (from_dlpack(raw.view(torch.int32)), from_dlpack(raw.view(torch.int64)[:74]),
                        Uint32(0), Uint32(0), map_views[0], Float32(0.0), Float32(1.0),
                        *map_views[1:], *([None] * (22 - len(map_views))), from_dlpack(y), from_dlpack(stats) if stats is not None else from_dlpack(raw.view(torch.int32)))
                    built = []
                    for index, module in enumerate(modules):
                        cubin = compile_kernel(module, args, identity,
                            lambda ptx, path: _assemble(ptx, path, identity, len(payloads) == 22, split_finalize and index == 1))
                        built.append(RoleBinary(4 + index, cubin, module.smem_bytes, 384, module.grid))
                    binaries = tuple(built)
                    _BINARY_CACHE[code_key] = binaries
                if compiler_identity(target, GCMoESingleKernel.__call__, Path(__file__).resolve().parents[2], 'gc_moe_single') != identity:
                    raise RuntimeError('compiler identity changed while preparing single worker')
                prepared = (payloads, binaries, weights)
                _CACHE[key] = prepared
    payloads, binaries, _ = prepared
    args = (ctypes.c_void_p(sym_buffer.buffer.data_ptr()), ref._sym_buffer_value(sym_buffer),
        ctypes.c_uint32(sym_buffer.rank_idx), ctypes.c_uint32(config.tokens),
        ctypes.c_float(config.clamp), ctypes.c_float(config.alpha), ctypes.c_void_p(y.data_ptr()),
        ctypes.c_void_p(stats.data_ptr() if stats is not None else sym_buffer.buffer.data_ptr()),
        *((ctypes.c_uint8 * 128).from_buffer_copy(p) for p in payloads))
    context.launch(binaries, [args] * len(binaries))
