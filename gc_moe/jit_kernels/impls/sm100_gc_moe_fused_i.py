"""Experimental static expert/I partitions, local FP32 reduction and scatter."""
import os
import ctypes
import hashlib
from pathlib import Path
from math import inf
import re
import torch
from cutlass import Float32,Uint32
from cutlass.cute.runtime import from_dlpack
from ...impls.sm100_fp8_fp4_gc_moe import GCMoERoleKernel
from ...impls.sm100_fp8_fp4_gc_moe_fused import GCMoEFusedIKernel
from ...impls.sm100_fused_i_reduce import FusedIReduce
from ...layout.fused_i import fused_i_plan
from ...runtime.gc_moe import RoleBinary,get_context
from ...runtime.jit import COMPILE_LOCK,compile_kernel,compiler_identity,assemble_ptx,ptx_target
from ..heuristics.gc_moe import get_ll_role_config
from . import sm100_fp8_fp4_gc_moe as ref
_CACHE={}
_BINARY_CACHE={}

def _convert_fused_map_uses(ptx: str, map_count: int,
                           sched_prefetch: bool = False, internal_trace: bool = False) -> str:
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
    if g2s_count != (20 if internal_trace else 28) or s2g_count != 0 or tensor_op_count != \
            g2s_count + s2g_count:
        raise RuntimeError('role2 TensorMap load/store PTX forms changed')
    selected_conversions = re.findall(
        r"(?m)^[ \t]*cvta\.param\.u64[ \t]+(%rd[0-9]+),[ \t]*"
        r"(%rd[0-9]+);[ \t]*$", ptx)
    loader_regs = {m.group(2) for m in g2s.finditer(ptx)}
    if (len(selected_conversions) != 4 or
            len(loader_regs) != 4 or
            loader_regs != {dst for dst, _ in selected_conversions} or
            len({src for _, src in selected_conversions}) != 4 or
            any(src in raw_map_regs for _, src in selected_conversions)):
        raise RuntimeError('role2 loader selected-map conversions changed')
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


def _assemble(ptx, dump_dir, identity, small, internal_trace):
    dump = Path('results/codex_ll_goal_1128/fused_ptx')
    dump.mkdir(parents=True, exist_ok=True)
    (dump / (hashlib.sha256(ptx.encode()).hexdigest()[:20] + '.ptx')).write_text(ptx)
    count = 22 if small else 18
    ptx = ref._clean_cute_ptx(ptx)
    if ptx_target(ptx) != identity.target:
        raise RuntimeError('fused worker target differs from compiler identity')
    formals = ref._entry_formals(ptx)
    expected = ('ptr', 'ptr', 'u32', 'u32', 'ptr', 'f32', 'f32') + ('ptr',) * (count - 1) + ('ptr', 'ptr')
    if len(formals) != len(expected):
        raise RuntimeError(f'fused worker formal count {len(formals)} != {len(expected)}')
    for i, (line, kind) in enumerate(zip(formals, expected)):
        pattern = (r'\.align\s+8\s+\.b8\s+\S+_param_' + str(i) + r'\[8\]'
                   if kind == 'ptr' else r'\.' + kind + r'\s+\S+_param_' + str(i))
        if not re.search(pattern + r',?\s*$', line):
            raise RuntimeError(f'fused worker formal {i} changed')
    # This worker writes local partials, so its peer pointer is dead.
    # Keep the launch ABI slot, but require exactly the unused declaration.
    peer_decl = re.compile(r"(?m)^([ \t]*\.param \.align 8 \.b8 )([A-Za-z0-9_.$]+_param_1)\[8\](,?)[ \t]*$")
    peer_matches = list(peer_decl.finditer(ptx))
    if len(peer_matches) != 1:
        raise RuntimeError('fused worker unused peer declaration changed')
    peer_name = peer_matches[0].group(2)
    if len(re.findall(r'(?<![A-Za-z0-9_.$])' + re.escape(peer_name) + r'(?![A-Za-z0-9_.$])', ptx)) != 1:
        raise RuntimeError('fused worker unexpectedly accesses peers')
    ptx = peer_decl.sub(lambda m: m.group(1) + m.group(2) + '[592]' + m.group(3), ptx, count=1)
    for i in (4, *range(7, count + 6)):
        ptx = ref._rewrite_value_formal(ptx, i, 128, 128, raw_param_address=True)
    ptx = _convert_fused_map_uses(ptx, count, internal_trace=internal_trace)
    formals = ref._entry_formals(ptx)
    order = (0, 1, 2, 3, 5, 6, count + 6, count + 7, 4, *range(7, count + 6))
    ptx = ptx.replace('\n'.join(formals), ',\n'.join(formals[i].rstrip().rstrip(',') for i in order), 1)
    return assemble_ptx(ptx, dump_dir, 'fused_value_params', target=identity.target,
                        ptxas_options=identity.ptxas_options)


def _assemble_reduce(ptx,path,identity):
    ptx=ref._clean_cute_ptx(ptx)
    formals=ref._entry_formals(ptx)
    if len(formals)!=4:
        raise RuntimeError('fused reducer ABI changed')
    ptx=ref._rewrite_value_formal(ptx,1,592,8)
    return assemble_ptx(ptx,path,'fused_reduce',target=identity.target,ptxas_options=identity.ptxas_options)

def launch_fused_i(config,y,l1_weights,l2_weights,sym_buffer,shared_l1_weights,shared_l2_weights,stats):
    if (config.hidden,config.intermediate,config.local_experts,config.shared_experts,sym_buffer.num_topk)!=(6144,2048,8,1,8):
        raise ValueError('fused I prototype requires the GLM decode geometry')
    if not 0<=config.tokens<=32:
        raise ValueError('fused I prototype requires T<=32')
    context=get_context(num_ranks=sym_buffer.group.size(),low_latency=True,ll_dispatch_sms=8,ll_dispatch_first=True)
    plan=fused_i_plan(config.hidden,config.intermediate,config.block_m,256,config.local_experts,
                      config.shared_experts,sym_buffer.group.size(),config.tokens,sym_buffer.num_topk)
    if plan.clusters*2>context.compute_sms:
        raise ValueError('fused static clusters exceed available compute SMs')
    # Reuse the checked dispatch/combine contract and encoded TensorMaps.
    # First-build compilation of the unused stock math cubin is outside timing.
    originals,args=ref.prepare_role_binaries(config,y,l1_weights,l2_weights,sym_buffer,
                       shared_l1_weights,shared_l2_weights,stats,context,low_latency=True,direct_pull=False)
    target=ref._device_compile_target(y.device)
    source_root=Path(__file__).resolve().parents[2]
    identity=compiler_identity(target,GCMoEFusedIKernel.__call__,source_root,'gc_moe_fused_i')
    reduce_identity=compiler_identity(target,FusedIReduce.__call__,source_root,'gc_moe_fused_i_reduce')
    key=(identity,reduce_identity,tuple((b.cubin,b.grid) for b in originals),
         tuple(bytes(x) for x in args[0]),y.data_ptr(),tuple(t.data_ptr() for pair in
         (l1_weights,l2_weights,shared_l1_weights,shared_l2_weights) for t in pair))
    prepared=_CACHE.get(key)
    if prepared is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('warm fused I weights/buffer before graph capture')
        with COMPILE_LOCK:
            prepared=_CACHE.get(key)
            if prepared is None:
                cfg=get_ll_role_config(2,config.block_m,sym_buffer.num_experts,config.hidden,
                                      local_experts=config.local_experts,direct_pull=False)
                worker=GCMoERoleKernel(2,8,plan.clusters*2,config.block_m,config.hidden,config.intermediate,
                       config.tokens,sym_buffer.group.size(),config.local_experts,config.shared_experts,
                       sym_buffer.num_max_tokens_per_rank,shared_weight_gran_k=config.shared_weight_gran_k,
                       ring_tokens=sym_buffer.layout.ring_tokens,sf_ring_tokens=sym_buffer.layout.sf_ring_tokens,
                       topk=sym_buffer.num_topk,activation_clamp=0.0 if config.clamp!=inf else inf,
                       fast_math=config.fast_math,role_config=cfg,
                       nvlink_timeout_secs=ref._get_gc_moe_nvlink_barrier_timeout_secs(),
                       routed_weight_linger=ref._routed_weight_linger(config,sym_buffer.num_topk),
                       low_latency=True,dispatch_first=True,fast_pub=True,pub_merge=True,fused_i=plan.part_i,
                       internal_trace=os.environ.get('GC_MOE_LL_INTERNAL_TRACE','0')=='1')
                fused=GCMoEFusedIKernel(worker)
                reducer=FusedIReduce(worker,plan)
                partials=torch.empty(plan.partial_shape,device=y.device,dtype=torch.float32)
                raw=sym_buffer.buffer
                maps=tuple(from_dlpack(raw[j*128:(j+1)*128]) for j in range(len(args[1])-6))
                compile_args=(from_dlpack(raw.view(torch.int32)),from_dlpack(raw.view(torch.int64)[:74]),
                              Uint32(0),Uint32(0),maps[0],Float32(0.0),Float32(1.0),*maps[1:],
                              *([None]*(22-len(maps))),from_dlpack(y),from_dlpack(partials))
                code_key=(identity,reduce_identity,tuple(sorted(vars(worker).items())),plan)
                bins=_BINARY_CACHE.get(code_key)
                if bins is None:
                    cubin=compile_kernel(fused,compile_args,identity,
                              lambda ptx,path:_assemble(ptx,path,identity,len(maps)==22,worker.internal_trace))
                    rb=compile_kernel(reducer,(from_dlpack(raw.view(torch.int32)),
                         from_dlpack(raw.view(torch.int64)[:74]),from_dlpack(partials.flatten()),Uint32(0)),
                         reduce_identity,lambda ptx,path:_assemble_reduce(ptx,path,reduce_identity))
                    bins=(RoleBinary(2,cubin,worker.smem_bytes,384,worker.compute_sms),
                          RoleBinary(4,rb,0,256,reducer.grid))
                    _BINARY_CACHE[code_key]=bins
                if compiler_identity(target,GCMoEFusedIKernel.__call__,source_root,'gc_moe_fused_i')!=identity:
                    raise RuntimeError('fused source changed during compilation')
                prepared=(partials,bins,sym_buffer,(l1_weights,l2_weights,shared_l1_weights,shared_l2_weights),y)
                _CACHE[key]=prepared
    partials,bins,*_=prepared
    partials.record_stream(torch.cuda.current_stream())
    ptr=ctypes.c_void_p(partials.data_ptr())
    math_args=(*args[1][:6],ctypes.c_void_p(y.data_ptr()),ptr,*args[1][6:])
    reduce_args=(args[0][0],args[0][1],ptr,args[0][2])
    context.launch([originals[0],bins[0],bins[1],originals[2]],
                   [args[0],math_args,reduce_args,args[2]])
