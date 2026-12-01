"""Opt-in CG1 integration with explicit readiness-aware graph dependencies; default GC/LL entry points are untouched."""
import ctypes
import os
from dataclasses import replace
import torch
import cutlass.cute as cute
from cutlass import Uint32,Float32
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cu
from ...apis.gc_moe import validate_call
from ...apis.gc_moe_ll import get_block_m_for_gc_moe_ll
from ...impls.sm100_cg1_pool import PoolCtaGemm
from ...runtime.gc_moe import get_context,_KernelArgs,_ok
from ...runtime.cg1_phase_graph import Cg1PhaseGraph
from .sm100_fp8_fp4_gc_moe import prepare_role_binaries
from .runtime_utils import (make_tma_2d_desc,make_tma_sf_desc,
                           make_tma_weights_3d_desc,make_tma_weights_2d_desc)

_CACHE={}
_TRACE_RUNS=[]

def get_pool_traces(buffer_pointer):
    records=[]
    for pointer,phase,grid,tiles,rows in _TRACE_RUNS:
        if pointer==buffer_pointer:
            values=rows.cpu().reshape(grid,8).tolist()
            records.append(dict(phase=phase,tiles=tiles,values=values))
    return records


def _maps(config,buffer,phase,routed,shared):
    k=config.hidden if phase==1 else config.intermediate
    rows=2*config.intermediate if phase==1 else config.hidden
    specs=[]
    for is_shared,pair in ((False,routed),(True,shared)):
        prefix='shared_' if is_shared else ''
        a=getattr(buffer,prefix+('l1_acts' if phase==1 else 'l2_acts'))
        sf=getattr(buffer,prefix+('l1_acts_sf' if phase==1 else 'l2_acts_sf'))
        gran=config.shared_weight_gran_k if is_shared else 32
        specs.extend((
            make_tma_2d_desc(a,k,a.shape[0],128,config.block_m,a.stride(-2),128),
            make_tma_weights_2d_desc(pair[0],128,128) if is_shared else make_tma_weights_3d_desc(pair[0],128,128),
            make_tma_sf_desc(sf,sf.shape[0],k,128,32,1,1,sf.stride(-1)),
            make_tma_sf_desc(pair[1],rows,k,128,gran,1 if is_shared else config.local_experts,1,pair[1].stride(-1))))
    encoded=b''.join(ctypes.string_at(s.encode().getPtr(),128) for s in specs)
    return torch.tensor(list(encoded),device=buffer.buffer.device,dtype=torch.uint8)

def _launch_phases(roles,compiled,stream):
    def launch_role(role):
        binary,loaded,function,args=role
        _ok(cu.cuLaunchKernel(function,binary.grid,1,1,binary.threads,1,1,
                             binary.smem_bytes,stream,args.pointer,0))
    launch_role(roles[0])
    for kernel,args in compiled:kernel(*args,stream)
    launch_role(roles[1])


def fp8_fp4_gc_moe_cg1(y,l1_weights,l2_weights,sym_buffer,
                      shared_l1_weights=None,shared_l2_weights=None,
                      cumulative_local_expert_recv_stats=None,recipe=(1,1,32),
                      activation='swiglu',activation_clamp=None,fast_math=True,
                      shared_recipe=None,activation_alpha=None,*,direct_pull=False,w2_stages=None,wide_epilogue=False,overlap_dispatch=False,persistent_m=False,overlap_w2=False):
    if w2_stages not in (None,2,3,4):raise ValueError("invalid W2 stage count")
    config=validate_call(y,l1_weights,l2_weights,sym_buffer,shared_l1_weights,
                         shared_l2_weights,cumulative_local_expert_recv_stats,recipe,
                         activation,activation_clamp,fast_math,shared_recipe,activation_alpha)
    if direct_pull or (config.hidden,config.intermediate,config.local_experts,config.shared_experts)!=(6144,2048,8,1):
        raise ValueError('CG1 prototype currently requires GLM geometry with staged inputs and SE1')
    if sym_buffer.group.size()>4 or not 0<=config.tokens<=32:
        raise ValueError('phase-ordered CG1 currently supports EP<=4,T<=32 without ring wrap')
    config=replace(config,block_m=get_block_m_for_gc_moe_ll(sym_buffer.group.size(),
        sym_buffer.num_experts,sym_buffer.num_max_tokens_per_rank,config.tokens,sym_buffer.num_topk))
    buffer=sym_buffer._for_call(config.shared_experts)
    tracing=os.environ.get("GC_MOE_CG1_INTERNAL_TRACE")=="1"
    tensors=(*l1_weights,*l2_weights,*shared_l1_weights,*shared_l2_weights)
    key=(torch.cuda.current_device(),config,tracing,w2_stages,wide_epilogue,overlap_dispatch,persistent_m,overlap_w2,buffer.buffer.data_ptr(),y.data_ptr(),
         tuple((t.data_ptr(),tuple(t.shape),t.stride()) for t in tensors),
         cumulative_local_expert_recv_stats.data_ptr() if cumulative_local_expert_recv_stats is not None else None)
    prepared=_CACHE.get(key)
    if prepared is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('warm up the CG1 prototype before CUDA Graph capture')
        context=get_context(num_ranks=buffer.group.size(),low_latency=True,ll_dispatch_sms=8,
                            ll_dispatch_first=True)
        if not context.primary_ctx_roles:
            raise ValueError('CG1 phase integration requires the primary CUDA context')
        binaries,arguments=prepare_role_binaries(config,y,l1_weights,l2_weights,buffer,
            shared_l1_weights,shared_l2_weights,cumulative_local_expert_recv_stats,context,
            low_latency=True,direct_pull=False)
        roles=[]
        for index in (0,2):
            binary=binaries[index];loaded=context._get_loaded_kernel(binary)
            _ok(cu.cuKernelSetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                       binary.smem_bytes,loaded.kernel,context.device))
            function=_ok(cu.cuKernelGetFunction(loaded.kernel))
            roles.append((binary,loaded,function,_KernelArgs(arguments[index])))
        maps=(_maps(config,buffer,1,l1_weights,shared_l1_weights),
              _maps(config,buffer,2,l2_weights,shared_l2_weights))
        peers=torch.tensor(tuple(int(p) for p in buffer.peer_addresses),device=y.device,dtype=torch.uint64)
        signal=from_dlpack(buffer.buffer.view(torch.int32));peer_view=from_dlpack(peers)
        rank,clamp=Uint32(buffer.rank_idx),Float32(config.clamp)
        stream=cu.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled=[]
        trace_owners=[]
        for phase,mapping in enumerate(maps,1):
            op=PoolCtaGemm(config,buffer,phase,tracing=tracing,w2_stages=w2_stages,wide_epilogue=wide_epilogue,overlap_dispatch=overlap_dispatch,persistent_m=persistent_m,overlap_w2=overlap_w2)
            trace=torch.zeros((op.grid*8 if tracing else 1,),device=y.device,dtype=torch.uint64)
            trace_owners.append(trace)
            args=(from_dlpack(mapping),signal,peer_view,rank,clamp,from_dlpack(trace))
            if tracing:_TRACE_RUNS.append((buffer.buffer.data_ptr(),phase,op.grid,op.tiles,trace))
            compiled.append((cute.compile(op,*args,stream,
                                          options='--gpu-arch sm_100a --opt-level 3'),args))
        phase_graph=None
        if overlap_dispatch:
            phase_graph=Cg1PhaseGraph(lambda s:_launch_phases(roles,compiled,s),
                                      (context,roles,compiled,maps,peers,tensors,buffer,y,trace_owners),
                                      overlap_w2=overlap_w2)
        # Retain every descriptor pointee, argument record and loaded code owner.
        prepared=(context,roles,compiled,phase_graph,maps,peers,tensors,buffer,y,cumulative_local_expert_recv_stats,trace_owners)
        _CACHE[key]=prepared
    context,roles,compiled,phase_graph,*owners=prepared
    stream=cu.CUstream(torch.cuda.current_stream().cuda_stream)
    if phase_graph is not None:
        phase_graph.launch(stream)
    else:
        _launch_phases(roles,compiled,stream)
