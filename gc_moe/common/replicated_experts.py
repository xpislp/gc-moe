"""Explicit prepared T1 backend for the replicated-expert experiment.

Collective preparation is outside capture and owns four independent full models.
The returned buffer is the actual forward input workspace; callers stage current
inputs/routes into it using the normal GC buffer layout. No output is cached.
Extra replica storage and preparation latency are part of this backend's cost.
This backend is explicit and limited to the validated GLM T1 geometry.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import os
import threading
import time
import torch
import torch.distributed as dist
import gc_moe

_CAPTURE_LOCK=threading.RLock()

@contextmanager
def _specialized_register_options():
    values={'GC_MOE_LL_SP32':'1','GC_MOE_LL_SP32_REGISTER':'1',
            'GC_MOE_LL_TASK_K_SPECIALIZE':'1','GC_MOE_LL_PHASE_CLONE':'2',
            'GC_MOE_LL_COMBINE_REGISTER':'1','GC_MOE_LL_SMALL_REGISTER_COMPARE':'1',
            'GC_MOE_LL_NO_RING_REUSE':'0','GC_MOE_LL_C_GRID':'144',
            'GC_MOE_LL_D_GRID':'8'}
    with _CAPTURE_LOCK:
        previous={key:os.environ.get(key) for key in values}
        os.environ.update(values)
        try:yield
        finally:
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value

@dataclass(frozen=True)
class PreparedReplicatedExperts:
    weight_sets: tuple
    group: object
    world_rank: int
    proof: dict

    def create_buffer(self):
        """Return the actual single-token input workspace, with global E32 ids."""
        return gc_moe.get_symm_buffer_for_gc_moe(self.group,32,1,8,6144,2048,1)

    def with_compressed_weights(self):
        """Prepare a new plan with driver-qualified compressed weight storage.

        Call outside graph capture on all participating world ranks. The four
        current routed/shared model sets are copied exactly, and the existing
        input workspace/group remains usable. The driver must grant compression;
        unsupported allocations fail rather than silently selecting another mode.
        Preparation temporarily holds both ordinary and compressed model owners.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('prepare compressed weights before graph capture')
        start=time.perf_counter();sets=[];models=[];allocations=[]
        for rotation,(routed,shared) in enumerate(self.weight_sets):
            pairs=gc_moe.clone_weights_for_gc_moe(*routed,*shared,compressible=True)
            for original_pair,copy_pair in zip((*routed,*shared),pairs):
                for original,copy in zip(original_pair,copy_pair):
                    assert original.shape==copy.shape and original.stride()==copy.stride() and original.dtype==copy.dtype
                    assert torch.equal(original.contiguous().view(torch.uint8),copy.contiguous().view(torch.uint8))
                    allocations.append(dict(copy._gc_vmm_info))
            sets.append((tuple(pairs[:2]),tuple(pairs[2:])))
            models.append(dict(model=rotation,routed_pointers=[t.data_ptr() for pair in pairs[:2] for t in pair],shared_pointers=[t.data_ptr() for pair in pairs[2:] for t in pair],routed_shapes=[list(t.shape) for pair in pairs[:2] for t in pair],routed_strides=[list(t.stride()) for pair in pairs[:2] for t in pair]))
        pointers=[p for m in models for p in m['routed_pointers']+m['shared_pointers']]
        assert len(pointers)==len(set(pointers))==32
        assert len(allocations)==32 and len({a['sequence'] for a in allocations})==32
        assert all(a['compression_requested']==a['compression_granted']==1 for a in allocations)
        torch.cuda.synchronize();dist.barrier()
        elapsed=time.perf_counter()-start
        proof=dict(self.proof,models=models,storage_policy='compressed_vmm',compression_allocations=allocations,compression_prepare_seconds=elapsed,replica_prepare_seconds=self.proof['replica_prepare_seconds']+elapsed,all4_compressed_models_exact_bytes_shapes_strides=True,preparation_outside_graph=True)
        return PreparedReplicatedExperts(tuple(sets),self.group,self.world_rank,proof)

    def forward(self,y,buffer,rotation=0):
        """Capture/launch one current token, choosing one of four model owners."""
        if rotation not in range(4) or tuple(y.shape)!=(1,6144) or y.dtype!=torch.bfloat16:
            raise ValueError('prepared backend requires T1 BF16 output and rotation0..3')
        if buffer.group is not self.group or buffer.group.size()!=1 or buffer.num_experts!=32 or buffer.num_topk!=8 or buffer.num_shared_experts!=1:
            raise ValueError('stage inputs in this plan\'s group1 E32 top8 shared1 buffer')
        weights,shared=self.weight_sets[rotation]
        with _specialized_register_options():
            gc_moe.fp8_fp4_gc_moe_ll(y,*weights,buffer,*shared,shared_recipe=(1,128,128),direct_pull=False)
        return y


def prepare_replicated_experts(raw_local_weights,native_weight_sets):
    """Collective EP4 setup; preserve exact raw Q/SF and native transformations.

    raw_local_weights contains routed L1/L2 pairs, each with eight local experts.
    native_weight_sets contains four (routed,shared) transformed model owners.
    The shared weights must already follow the original shared1/gran128 recipe.
    All four world ranks must call once in the same order before graph capture.
    """
    if not dist.is_initialized() or dist.get_world_size()!=4 or len(native_weight_sets)!=4:
        raise ValueError('prepare requires initialized EP4 and four physical model sets')
    rank=dist.get_rank();start=time.perf_counter();full_raw=[]
    if len(raw_local_weights)!=2 or any(len(pair)!=2 or any(t.shape[0]!=8 for t in pair) for pair in raw_local_weights):
        raise ValueError('raw routed weights must contain L1/L2 Q,SF with eight local experts')
    for pair in raw_local_weights:
        gathered=[]
        for original in pair:
            source=original.contiguous();parts=[torch.empty_like(source) for _ in range(4)]
            dist.all_gather(parts,source)
            logical=torch.cat(parts,dim=0)
            merged=torch.empty_strided(tuple(logical.shape),original.stride(),device=source.device,dtype=source.dtype)
            merged.copy_(logical)
            assert merged.stride()==original.stride()
            assert torch.equal(merged[rank*8:(rank+1)*8].contiguous().view(torch.uint8),source.contiguous().view(torch.uint8))
            gathered.append(merged)
        full_raw.append(tuple(gathered))
    transformed=gc_moe.transform_weights_for_gc_moe(*full_raw);sets=[];models=[]
    for rotation,(_,shared) in enumerate(native_weight_sets):
        routed=tuple(tuple(t.clone() for t in pair) for pair in transformed)
        for reference_pair,copy_pair in zip(transformed,routed):
            for reference,copy in zip(reference_pair,copy_pair):
                assert reference.shape==copy.shape and reference.stride()==copy.stride()
                assert torch.equal(reference.contiguous().view(torch.uint8),copy.contiguous().view(torch.uint8))
        sets.append((routed,shared));models.append(dict(model=rotation,routed_pointers=[t.data_ptr() for pair in routed for t in pair],shared_pointers=[t.data_ptr() for pair in shared if pair is not None for t in pair],routed_shapes=[list(t.shape) for pair in routed for t in pair],routed_strides=[list(t.stride()) for pair in routed for t in pair]))
    pointers=[p for row in models for p in row['routed_pointers']+row['shared_pointers']]
    assert len(pointers)==len(set(pointers))==32
    groups=[dist.new_group([r]) for r in range(4)];group=groups[rank]
    assert group.size()==1 and dist.get_rank(group)==0
    torch.cuda.synchronize();dist.barrier()
    proof=dict(rank=rank,world=4,models=models,all_own_raw_rank_slices_bitwise=True,all4_transformed_clones_bitwise=True,replica_prepare_seconds=time.perf_counter()-start,preparation_outside_graph=True,prepared_API=True)
    return PreparedReplicatedExperts(tuple(sets),group,rank,proof)
