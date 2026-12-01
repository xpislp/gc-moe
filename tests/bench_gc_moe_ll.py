"""Standalone Torch/CuTe correctness + EP4-as-EP32 workload benchmark.

No DeepGEMM dependency. Synthetic weights with GLM5.2 geometry, not model
checkpoint accuracy. Run with torchrun --nproc_per_node=4. Default E=8*world,
so each GPU keeps eight experts and balanced M/expert=T at EP4 and EP32.
"""
from pathlib import Path
import argparse
import json
import hashlib
import os
import statistics
import subprocess
import importlib.metadata
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
import gc_moe


def git_output(*args):
    result = subprocess.run(['git', *args], text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def quantize(x, fp4=False, gran=32, shared_block=False):
    x = x.float()
    g = x.reshape(*x.shape[:-1], x.shape[-1] // gran, gran)
    amax = g.abs().amax(-1)
    if shared_block:
        amax = amax.reshape(-1, 128, amax.shape[-1]).amax(1, keepdim=True).expand(-1, 128, -1).reshape_as(amax)
    scale = torch.exp2(torch.ceil(torch.log2((amax / (6 if fp4 else 448)).clamp_min(1e-10))))
    normalized = g / scale[..., None]
    if fp4:
        bounds = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], device=x.device)
        code = torch.bucketize(normalized.abs().contiguous(), bounds).to(torch.uint8)
        # round ties to even E2M1 mantissa
        for j in range(7):
            if (j + 1) % 2 == 0:
                code = torch.where(normalized.abs() == bounds[j], j + 1, code)
        code |= (normalized < 0).to(torch.uint8) * 8
        code = code.reshape_as(x)
        payload = (code[..., ::2] | (code[..., 1::2] << 4)).view(torch.int8)
    else:
        payload = normalized.to(torch.float8_e4m3fn).reshape_as(x)
    exponents = (torch.log2(scale).to(torch.int32) + 127).to(torch.uint8)
    exponents = torch.nn.functional.pad(exponents, (0, (-exponents.shape[-1]) % 4))
    sf = exponents.contiguous().view(torch.int32)
    # original SF is MN-major, preserving the transform's strides
    sf = sf.transpose(-1, -2).contiguous().transpose(-1, -2)
    return payload, sf


def dequant(pair, fp4=False, gran=32):
    q, packed = pair
    sf = torch.exp2(packed.contiguous().view(torch.uint8).float() - 127)
    if fp4:
        code = torch.stack((q & 15, (q >> 4) & 15), -1).flatten(-2)
        table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=q.device)
        q = table[(code & 7).long()] * torch.where((code & 8) != 0, -1., 1.)
    return q.float() * sf.repeat_interleave(gran, -1)[..., :q.shape[-1]]


def linear(x, weights, weight=None):
    gate, up = (x @ weights[0].T).to(torch.bfloat16).float().chunk(2, -1)
    mid = gate * torch.sigmoid(gate) * up
    if weight is not None:
        mid *= weight[:, None]
    mid = dequant(quantize(mid))
    return (mid @ weights[1].T).to(torch.bfloat16).float()


def reference(x, idx, prob, raw_weights, shared, rank, world):
    gathered = []
    for a in (x, idx, prob):
        peers = [torch.empty_like(a) for _ in range(world)]
        dist.all_gather(peers, a)
        gathered.append(torch.cat(peers))
    ax, ai, ap = gathered
    result = torch.zeros_like(ax)
    for e in range(raw_weights[0][0].shape[0]):
        rows, slots = (ai == rank * raw_weights[0][0].shape[0] + e).nonzero(as_tuple=True)
        if rows.numel():
            ws = [dequant((q[e], sf[e]), True) for q, sf in raw_weights]
            result.index_add_(0, rows, linear(ax[rows], ws, ap[rows, slots]))
    dist.all_reduce(result)
    result = result[rank * x.shape[0]:(rank+1) * x.shape[0]]
    if shared:
        result += linear(x, [dequant(w, gran=128) for w in shared])
    return result.to(torch.bfloat16)


def stage(buffer, x, idx, prob, tokens, experts, world, topk, variant):
    buffer.x[:tokens].copy_(x[0])
    buffer.x_sf[:tokens].copy_(x[1])
    buffer.topk_idx[:tokens].copy_(idx)
    buffer.topk_weights[:tokens].copy_(prob)
    if buffer.num_shared_experts:
        query = gc_moe.get_block_m_for_gc_moe if variant == "gc" else gc_moe.get_block_m_for_gc_moe_ll
        query_options = {} if variant in ("gc", "ll", "ll_noff", "ll_nopf", "ll_now1", "ll_ba", "ll_fp", "ll_pm", "ll_nofp", "ll_nopm", "ll_wu", "ll_nowu", "ll_is", "ll_pns", "ll_dns") else dict(direct_pull=variant in ("ll_direct", "ll_pipeline"))
        if variant in ('ll_dns_shared', 'll_dns_overlap', 'll_dns_bulk', 'll_dns_cohort', 'll_dns_c8', 'll_dns_c16', 'll_dns_ack'):
            query_options['dense'] = True
        bm = query(world, experts, buffer.num_max_tokens_per_rank, tokens, topk, **query_options)
        rows = torch.arange(tokens, device='cuda')
        u = rows % bm
        sf_rows = rows // bm * ((bm + 127)//128*128) + (u//128)*128 + (u%32)*4 + (u%128)//32
        buffer.shared_l1_acts_sf.zero_()
        buffer.shared_l1_acts_sf[sf_rows] = x[1]


def metrics(actual, expected):
    a, b = actual.float().flatten(), expected.float().flatten()
    rel = (a - b).norm() / b.norm().clamp_min(1e-20)
    cos = (torch.nn.functional.cosine_similarity(a, b, dim=0)
           if b.norm().item() else torch.tensor(float(torch.equal(a,b)),device='cuda'))
    values = torch.tensor([rel, cos, ((a-b).abs().max() if a.numel() else 0.), float(torch.isfinite(a).all())], device='cuda')
    peers = [torch.empty_like(values) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, values)
    vals = [v.tolist() for v in peers]
    assert all(v[0] < .025 and v[1] > .999 and v[3] for v in vals), vals
    return vals


def compare_split_to_stock(actual,stock):
    # FP32 I-partials reassociate addition. Do not relax unchanged variants'
    # bitwise gate; explicitly quantify and bound only this split-K path.
    a,b=actual.float(),stock.float()
    delta=(a-b).abs()
    values=torch.stack(((a-b).norm()/b.norm().clamp_min(1e-20),
                        delta.max()/b.abs().max().clamp_min(1e-20),
                        delta.max(),(a!=b).float().mean()))
    dist.all_reduce(values,op=dist.ReduceOp.MAX)
    error=values.tolist()
    assert error[0]<1e-3 and error[1]<=.02 and torch.isfinite(values).all(), ('split differs from stock',error)
    return dict(relative_l2=error[0],relative_peak=error[1],max_abs=error[2],different_fraction=error[3])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokens', default='4,8,16,32')
    p.add_argument('--hidden', type=int, default=6144)
    p.add_argument('--intermediate', type=int, default=2048)
    p.add_argument('--local-experts', type=int, default=8)
    p.add_argument('--topk', type=int, default=8)
    p.add_argument('--shared', type=int, default=1, choices=(0,1))
    p.add_argument('--variants', default='gc,ll_stage,ll_direct')
    p.add_argument('--patterns', default='balanced,random,skew,empty,mixed')
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--graph-calls', type=int, default=20)
    p.add_argument('--warmup-graphs', type=int, default=20)
    p.add_argument('--shared-ll-buffer', action='store_true',
                   help='Use identical input/work/output addresses across sequential LL variants')
    p.add_argument('--weight-rotations', type=int, default=0,
                   help='Distinct-address weight sets to execute before each timed target call')
    p.add_argument('--stress-replays', type=int, default=0,
                   help='Changing-input replay checks with rank-skew; not timed')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--output', default='results/gc_moe_ll.json')
    args = p.parse_args()
    if args.weight_rotations < 0:
        p.error('--weight-rotations must be nonnegative')
    rank = int(os.environ.get('RANK', '0')); world = int(os.environ.get('WORLD_SIZE', '1'))
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    dist.init_process_group('nccl', device_id=torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0'))))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    h, i, le, k = args.hidden, args.intermediate, args.local_experts, args.topk
    e = le * world
    assert k <= e
    assert torch.cuda.get_device_capability()[0] == 10
    if rank == 0: print('CONFIG', vars(args), 'EP', world, flush=True)
    torch.manual_seed(17 + rank)
    raw = tuple(quantize(torch.randn(shape, device=device, dtype=torch.bfloat16)*.05, True)
                for shape in ((le, 2*i, h), (le, h, i)))
    weights = gc_moe.transform_weights_for_gc_moe(*raw)
    shared = None; sw = (None, None)
    if args.shared:
        torch.manual_seed(11)
        shared = tuple(quantize(torch.randn(shape, device=device, dtype=torch.bfloat16)*.05,
                                gran=128, shared_block=True)
                       for shape in ((2*i,h),(h,i)))
        sw = gc_moe.transform_weights_for_gc_moe(*shared)
    weight_sets = [(weights, sw)]
    for _ in range(args.weight_rotations):
        weight_sets.append((tuple(tuple(t.clone() for t in pair) for pair in weights),
            tuple(tuple(t.clone() for t in pair) if pair is not None else None for pair in sw)))
    variants = args.variants.split(',')
    vmm_weight_sets={}
    vmm_proof=[]
    vmm_order=os.environ.get('GC_MOE_VMM_ALLOC_ORDER','plain,comp').split(',')
    if any(v.startswith(('ll_vmm_','ll_kspec')) for v in variants):
        assert sorted(vmm_order)==['comp','plain']
        local_proof={'rank':rank,'allocation_order':vmm_order,'styles':{}}
        for style in vmm_order:
            copied=[];allocation_info=[]
            for source_weights,source_sw in weight_sets:
                copied_pairs=gc_moe.clone_weights_for_gc_moe(
                    *source_weights,*source_sw,compressible=style=='comp')
                for pair,cloned in zip((*source_weights,*source_sw),copied_pairs):
                    if pair is not None:
                        assert all(a.shape==b.shape and a.stride()==b.stride() and a.dtype==b.dtype
                                   for a,b in zip(pair,cloned))
                        allocation_info.extend(t._gc_vmm_info for t in cloned)
                copied.append((tuple(copied_pairs[:2]),tuple(copied_pairs[2:])))
            vmm_weight_sets[style]=copied
            assert len(allocation_info)==(4 if args.shared else 2)*2*len(weight_sets)
            assert all(a['compression_granted']==int(style=='comp') for a in allocation_info)
            local_proof['styles'][style]=allocation_info
        # Both styles and all rotations must be separate allocations, with
        # fresh cuMemCreate calls rather than aliases of a shared handle.
        intervals=sorted((a['ptr'],a['ptr']+a['mapped_bytes'])
            for records in local_proof['styles'].values() for a in records)
        assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:]))
        geometry=('payload_bytes','mapped_bytes','granularity')
        assert all(tuple(a[k] for k in geometry)==tuple(b[k] for k in geometry)
            for a,b in zip(local_proof['styles']['plain'],local_proof['styles']['comp']))
        native_ptrs={t.data_ptr() for weights_pair,shared_pair in weight_sets
            for pair in (*weights_pair,*shared_pair) if pair is not None for t in pair}
        assert native_ptrs.isdisjoint(a[0] for a in intervals)
        torch.cuda.synchronize()
        vmm_proof=[None for _ in range(world)]
        dist.all_gather_object(vmm_proof,local_proof)
        if rank==0:print('VMM_STORAGE_PASS',
            [(p['rank'],{s:len(v) for s,v in p['styles'].items()}) for p in vmm_proof],flush=True)
    results = []
    for tokens in map(int, args.tokens.split(',')):
        buffers = {v: gc_moe.get_symm_buffer_for_gc_moe(dist.group.WORLD,e,max(tokens,1),k,h,i,args.shared)
                   for v in variants}
        ys = {v: torch.empty((tokens,h),device=device,dtype=torch.bfloat16) for v in variants}
        # Keep independent allocations alive, but remove address placement
        # from the LL comparison. Variants execute sequentially and every
        # replay completes its cleanup/generation protocol on the same pool.
        independent_buffers, independent_ys = dict(buffers), dict(ys)
        if args.shared_ll_buffer:
            ll_names = [v for v in variants if v != 'gc']
            if ll_names:
                first_ll = ll_names[0]
                for v in ll_names:
                    buffers[v], ys[v] = buffers[first_ll], ys[first_ll]
        def call(v, weight_set=0):
            os.environ['GC_MOE_LL_C_GRID']=v.split('_cgrid',1)[1].split('_',1)[0] if '_cgrid' in v else 'auto'
            if '_cgriddefault' in v:os.environ.pop('GC_MOE_LL_C_GRID',None)
            os.environ['GC_MOE_LL_D_GRID']=v.split('_dgrid',1)[1].split('_',1)[0] if '_dgrid' in v else 'auto'
            if '_dgriddefault' in v:os.environ.pop('GC_MOE_LL_D_GRID',None)
            os.environ['GC_MOE_LL_D_GRID_RANK_MASK']=v.split('_mask',1)[1].split('_',1)[0] if '_mask' in v else '15'
            os.environ['GC_MOE_LL_PHASE_CLONE']=v.split('_pclone',1)[1].split('_',1)[0] if '_pclone' in v else 'auto'
            os.environ['GC_MOE_LL_SMALL_REGISTER_COMPARE']='0' if '_freg_oldauto' in v else '1' if '_freg_on' in v else '2'
            os.environ['GC_MOE_LL_TASK_K_SPECIALIZE']='1' if '_kspec1' in v else '0' if '_kspec0' in v else 'auto'
            code=v.removesuffix('_null').rsplit('_sfkeep',1)[-1] if '_sfkeep' in v else None
            if code is not None and code != '1':
                raise ValueError('unknown selected SF linger variant')
            os.environ['GC_MOE_LL_SF_LINGER']=('0' if '_sf_off' in v else code or 'auto')
            style=('comp' if v.startswith('ll_vmm_comp') else
                   'plain' if v.startswith('ll_vmm_plain') else None)
            os.environ['GC_MOE_LL_VMM_KIND']=style or 'native'
            current_weights, current_sw = (vmm_weight_sets[style][weight_set]
                if style else weight_sets[weight_set])
            fn = gc_moe.fp8_fp4_gc_moe if v == 'gc' else gc_moe.fp8_fp4_gc_moe_ll
            if v in ('ll_cg1','ll_cg1_s3','ll_cg1_wide','ll_cg1_overlap','ll_cg1_pm','ll_cg1_pm_overlap','ll_cg1_pm_full_overlap'):
                from gc_moe.jit_kernels.impls.sm100_cg1_pool import fp8_fp4_gc_moe_cg1
                fn = fp8_fp4_gc_moe_cg1
            kwargs = {} if v in ('gc', 'll', 'll_noff', 'll_nopf', 'll_now1', 'll_ba', 'll_fp', 'll_pm', 'll_nofp', 'll_nopm', 'll_wu', 'll_nowu', 'll_is', 'll_pns', 'll_dns', 'll_dns_shared', 'll_dns_overlap', 'll_dns_bulk', 'll_dns_cohort', 'll_dns_c8', 'll_dns_c16', 'll_dns_ack') else dict(direct_pull=v in ('ll_direct', 'll_pipeline'))
            previous_combine_register = os.environ.get('GC_MOE_LL_COMBINE_REGISTER')
            os.environ['GC_MOE_LL_COMBINE_REGISTER'] = (('0' if tokens==1 else 'auto') if '_freg_oldauto' in v
                else '1' if '_freg_on' in v else '0' if v == 'll_combine_bulk'
                else '1' if v == 'll_combine_reg' else 'auto')
            previous_reg = os.environ.get('GC_MOE_LL_W2_REG_SCATTER')
            os.environ['GC_MOE_LL_W2_REG_SCATTER'] = '1' if v == 'll_regscatter' else '0'
            if v.startswith('ll_cg1'):
                kwargs.update(w2_stages=3 if v.endswith(('s3','wide','overlap','pm')) else None,wide_epilogue='wide' in v or v.endswith(('overlap','pm')),overlap_dispatch=v.endswith('overlap'),persistent_m='_pm' in v,overlap_w2='_full_overlap' in v)
            previous_gather = os.environ.get('GC_MOE_LL_DEST_GATHER')
            os.environ['GC_MOE_LL_DEST_GATHER'] = '1' if v == 'll_dest_gather' else '0'
            previous_tail = os.environ.get('GC_MOE_LL_STATIC_TAIL')
            os.environ['GC_MOE_LL_STATIC_TAIL'] = '1' if v == 'll_static_tail' else '0'
            previous_prefill = os.environ.get('GC_MOE_LL_STATIC_PREFILL')
            os.environ['GC_MOE_LL_STATIC_PREFILL'] = '1' if v == 'll_static_prefill' else '0'
            previous_static = os.environ.get('GC_MOE_LL_STATIC_EXPERTS')
            os.environ['GC_MOE_LL_STATIC_EXPERTS'] = '1' if v in ('ll_static_experts', 'll_static_prefill', 'll_static_tail') else '0'
            previous_fused = os.environ.get('GC_MOE_LL_FUSED_I')
            os.environ['GC_MOE_LL_FUSED_I'] = '1' if v == 'll_fused_i' else '0'
            previous_tuning = os.environ.get('GC_MOE_LL_TUNING')
            if v == 'll_legacy':
                os.environ['GC_MOE_LL_TUNING'] = '0'
            previous_ff = os.environ.get('GC_MOE_LL_FINALIZE_FIRST')
            if v == 'll_noff':
                os.environ['GC_MOE_LL_FINALIZE_FIRST'] = '0'
            previous_split = os.environ.get('GC_MOE_LL_SINGLE_SPLIT_FINALIZE')
            os.environ['GC_MOE_LL_SINGLE_SPLIT_FINALIZE'] = '1' if v == 'll_single_split' else '0'
            previous_single = os.environ.get('GC_MOE_LL_SINGLE_KERNEL')
            os.environ['GC_MOE_LL_SINGLE_KERNEL'] = '1' if v in ('ll_single', 'll_single_fixed', 'll_single_split') else '0'
            previous_join = os.environ.get('GC_MOE_LL_SINGLE_JOIN_DISPATCH')
            os.environ['GC_MOE_LL_SINGLE_JOIN_DISPATCH'] = '0' if v in ('ll_single_fixed', 'll_single_split') else '1'
            previous_nr = os.environ.get('GC_MOE_LL_NO_RING_REUSE')
            os.environ['GC_MOE_LL_NO_RING_REUSE'] = ('auto' if '_sfkeep' in v or '_sf_off' in v or v.startswith(('ll_vmm_','ll_kspec','ll_freg','ll_pclone','ll_cgrid','ll_dgrid')) or v.removesuffix('_null') in ('ll', 'll_control', 'll_combine_bulk', 'll_combine_reg')
                else '1' if v == 'll_nowrap' else '0')
            previous_dw = os.environ.get('GC_MOE_LL_DISPATCH_WARPS')
            os.environ['GC_MOE_LL_DISPATCH_WARPS'] = v.rsplit('_dw',1)[1] if '_dw' in v else '0'
            previous_pf = os.environ.get('GC_MOE_LL_W2_PREFETCH')
            if v == 'll_nopf':
                os.environ['GC_MOE_LL_W2_PREFETCH'] = '0'
            previous_w1 = os.environ.get('GC_MOE_LL_W1_PREFETCH')
            if v == 'll_now1':
                os.environ['GC_MOE_LL_W1_PREFETCH'] = '0'
            previous_ba = os.environ.get('GC_MOE_LL_B_AHEAD')
            if v == 'll_ba':
                os.environ['GC_MOE_LL_B_AHEAD'] = '1'
            previous_fp = os.environ.get('GC_MOE_LL_FAST_PUB')
            if v == 'll_fp':
                os.environ['GC_MOE_LL_FAST_PUB'] = '1'
            if v == 'll_nofp':
                os.environ['GC_MOE_LL_FAST_PUB'] = '0'
            previous_pm = os.environ.get('GC_MOE_LL_PUB_MERGE')
            if v == 'll_pm':
                os.environ['GC_MOE_LL_FAST_PUB'] = '1'
                os.environ['GC_MOE_LL_PUB_MERGE'] = '1'
            if v == 'll_nopm':
                os.environ['GC_MOE_LL_FAST_PUB'] = '1'
                os.environ['GC_MOE_LL_PUB_MERGE'] = '0'
            previous_wu = os.environ.get('GC_MOE_LL_W1_WARMUP')
            if v == 'll_wu':
                os.environ['GC_MOE_LL_W1_WARMUP'] = '1'
            if v == 'll_nowu':
                os.environ['GC_MOE_LL_W1_WARMUP'] = '0'
            previous_is = os.environ.get('GC_MOE_LL_INC_SCHED')
            if v == 'll_is':
                os.environ['GC_MOE_LL_INC_SCHED'] = '1'
            previous_pns = os.environ.get('GC_MOE_LL_PUB_NOSYNC')
            if v == 'll_pns':
                os.environ['GC_MOE_LL_PUB_NOSYNC'] = '1'
            previous_dns = os.environ.get('GC_MOE_LL_DENSE')
            previous_dns_ack = os.environ.get('GC_MOE_LL_DENSE_ACK')
            previous_dns_warps = os.environ.get('GC_MOE_LL_DENSE_COHORT_WARPS')
            previous_dns_cohort = os.environ.get('GC_MOE_LL_DENSE_COHORT')
            previous_dns_overlap = os.environ.get('GC_MOE_LL_DENSE_OVERLAP')
            previous_dns_shared = os.environ.get('GC_MOE_LL_DENSE_SHARED_A')
            if v in ('ll_dns', 'll_dns_shared', 'll_dns_overlap', 'll_dns_bulk', 'll_dns_cohort', 'll_dns_c8', 'll_dns_c16', 'll_dns_ack'):
                os.environ['GC_MOE_LL_DENSE'] = '1'
                os.environ['GC_MOE_LL_DENSE_ACK'] = '1' if v == 'll_dns_ack' else '0'
                os.environ['GC_MOE_LL_DENSE_COHORT'] = '1' if v in ('ll_dns_cohort', 'll_dns_c8', 'll_dns_c16', 'll_dns_ack') else '0'
                os.environ['GC_MOE_LL_DENSE_COHORT_WARPS'] = '8' if v in ('ll_dns_c8', 'll_dns_ack') else '16' if v == 'll_dns_c16' else '32'
                os.environ['GC_MOE_LL_DENSE_SHARED_A'] = '0' if v == 'll_dns' else '1'
                os.environ['GC_MOE_LL_DENSE_OVERLAP'] = '2' if v == 'll_dns_bulk' else '1' if v in ('ll_dns_overlap', 'll_dns_cohort', 'll_dns_c8', 'll_dns_c16', 'll_dns_ack') else '0'
            previous = os.environ.get('GC_MOE_LL_DIRECT_PIPELINE')
            if v in ('ll_direct', 'll_pipeline'):
                os.environ['GC_MOE_LL_DIRECT_PIPELINE'] = '1' if v == 'll_pipeline' else '0'
            try:
                fn(ys[v], *current_weights, buffers[v], *current_sw, shared_recipe=(1,128,128), **kwargs)
            finally:
                if previous_gather is None:
                    os.environ.pop('GC_MOE_LL_DEST_GATHER', None)
                else:
                    os.environ['GC_MOE_LL_DEST_GATHER'] = previous_gather
                if previous_tail is None:
                    os.environ.pop('GC_MOE_LL_STATIC_TAIL', None)
                else:
                    os.environ['GC_MOE_LL_STATIC_TAIL'] = previous_tail
                if previous_prefill is None:
                    os.environ.pop('GC_MOE_LL_STATIC_PREFILL', None)
                else:
                    os.environ['GC_MOE_LL_STATIC_PREFILL'] = previous_prefill
                if previous_static is None:
                    os.environ.pop('GC_MOE_LL_STATIC_EXPERTS', None)
                else:
                    os.environ['GC_MOE_LL_STATIC_EXPERTS'] = previous_static
                if previous_fused is None:
                    os.environ.pop('GC_MOE_LL_FUSED_I', None)
                else:
                    os.environ['GC_MOE_LL_FUSED_I'] = previous_fused
                if previous_reg is None:
                    os.environ.pop('GC_MOE_LL_W2_REG_SCATTER', None)
                else:
                    os.environ['GC_MOE_LL_W2_REG_SCATTER'] = previous_reg
                if previous_join is None:
                    os.environ.pop('GC_MOE_LL_SINGLE_JOIN_DISPATCH', None)
                else:
                    os.environ['GC_MOE_LL_SINGLE_JOIN_DISPATCH'] = previous_join
                for key, value in (('GC_MOE_LL_NO_RING_REUSE', previous_nr), ('GC_MOE_LL_SINGLE_SPLIT_FINALIZE', previous_split), ('GC_MOE_LL_SINGLE_KERNEL', previous_single), ('GC_MOE_LL_DISPATCH_WARPS', previous_dw)):
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                if previous_dns_ack is None:
                    os.environ.pop('GC_MOE_LL_DENSE_ACK', None)
                else:
                    os.environ['GC_MOE_LL_DENSE_ACK'] = previous_dns_ack
                if previous_dns_warps is None:
                    os.environ.pop('GC_MOE_LL_DENSE_COHORT_WARPS', None)
                else:
                    os.environ['GC_MOE_LL_DENSE_COHORT_WARPS'] = previous_dns_warps
                if previous_dns_cohort is None:
                    os.environ.pop('GC_MOE_LL_DENSE_COHORT', None)
                else:
                    os.environ['GC_MOE_LL_DENSE_COHORT'] = previous_dns_cohort
                if previous_dns_overlap is None:
                    os.environ.pop('GC_MOE_LL_DENSE_OVERLAP', None)
                else:
                    os.environ['GC_MOE_LL_DENSE_OVERLAP'] = previous_dns_overlap
                if previous_dns_shared is None:
                    os.environ.pop('GC_MOE_LL_DENSE_SHARED_A', None)
                else:
                    os.environ['GC_MOE_LL_DENSE_SHARED_A'] = previous_dns_shared
                if previous_tuning is None:
                    os.environ.pop('GC_MOE_LL_TUNING', None)
                else:
                    os.environ['GC_MOE_LL_TUNING'] = previous_tuning
                if previous_ff is None:
                    os.environ.pop('GC_MOE_LL_FINALIZE_FIRST', None)
                else:
                    os.environ['GC_MOE_LL_FINALIZE_FIRST'] = previous_ff
                if previous_pf is None:
                    os.environ.pop('GC_MOE_LL_W2_PREFETCH', None)
                else:
                    os.environ['GC_MOE_LL_W2_PREFETCH'] = previous_pf
                if previous_w1 is None:
                    os.environ.pop('GC_MOE_LL_W1_PREFETCH', None)
                else:
                    os.environ['GC_MOE_LL_W1_PREFETCH'] = previous_w1
                if previous_ba is None:
                    os.environ.pop('GC_MOE_LL_B_AHEAD', None)
                else:
                    os.environ['GC_MOE_LL_B_AHEAD'] = previous_ba
                if previous_fp is None:
                    os.environ.pop('GC_MOE_LL_FAST_PUB', None)
                else:
                    os.environ['GC_MOE_LL_FAST_PUB'] = previous_fp
                if previous_pm is None:
                    os.environ.pop('GC_MOE_LL_PUB_MERGE', None)
                else:
                    os.environ['GC_MOE_LL_PUB_MERGE'] = previous_pm
                if previous_wu is None:
                    os.environ.pop('GC_MOE_LL_W1_WARMUP', None)
                else:
                    os.environ['GC_MOE_LL_W1_WARMUP'] = previous_wu
                if previous_is is None:
                    os.environ.pop('GC_MOE_LL_INC_SCHED', None)
                else:
                    os.environ['GC_MOE_LL_INC_SCHED'] = previous_is
                if previous_pns is None:
                    os.environ.pop('GC_MOE_LL_PUB_NOSYNC', None)
                else:
                    os.environ['GC_MOE_LL_PUB_NOSYNC'] = previous_pns
                if previous_combine_register is None:
                    os.environ.pop('GC_MOE_LL_COMBINE_REGISTER', None)
                else:
                    os.environ['GC_MOE_LL_COMBINE_REGISTER'] = previous_combine_register
                if previous_dns is None:
                    os.environ.pop('GC_MOE_LL_DENSE', None)
                else:
                    os.environ['GC_MOE_LL_DENSE'] = previous_dns
                if previous is None:
                    os.environ.pop('GC_MOE_LL_DIRECT_PIPELINE', None)
                else:
                    os.environ['GC_MOE_LL_DIRECT_PIPELINE'] = previous
        graphs = {}
        timing = {}
        for pattern_index, pattern in enumerate(args.patterns.split(',')):
            torch.manual_seed(1000 + rank + tokens + pattern_index * 10000)
            x = quantize(torch.randn((tokens,h),device=device)*.5)
            if pattern == 'balanced':
                idx = ((torch.arange(tokens, device=device)[:,None]+rank*tokens)*k + torch.arange(k,device=device)[None,:]) % e
            elif pattern == 'empty':
                idx = torch.full((tokens,k),-1,device=device,dtype=torch.int64)
            elif pattern == 'skew':
                idx = torch.arange(k,device=device)[None,:].expand(tokens,-1).contiguous()
            else:
                idx = torch.rand((tokens,e),device=device).topk(k,dim=-1).indices
            if pattern == 'mixed':
                mask = (torch.arange(tokens*k,device=device).reshape(tokens,k)+rank) % 3 == 0
                idx = idx.masked_fill(mask,-1)
            prob = torch.randn((tokens,k),device=device).softmax(-1)
            expected = reference(dequant(x),idx,prob,raw,shared,rank,world)
            stock_output = None
            for v in variants:
                stage(buffers[v],x,idx,prob,tokens,e,world,k,v)
                dist.barrier(); torch.cuda.synchronize()
                if rank == 0: print('CHECK',tokens,pattern,v,flush=True)
                call(v); torch.cuda.synchronize()
                errs = metrics(ys[v],expected)
                if v not in graphs:
                    graph = torch.cuda.CUDAGraph()
                    for w in range(1, len(weight_sets)): call(v, w)
                    torch.cuda.synchronize()
                    timing[v] = [(torch.cuda.Event(enable_timing=True, external=True),
                                  torch.cuda.Event(enable_timing=True, external=True))
                                 for _ in range(args.graph_calls)] if args.weight_rotations else []
                    with torch.cuda.graph(graph):
                        for j in range(args.graph_calls):
                            for w in range(1, len(weight_sets)): call(v, w)
                            if timing[v]: timing[v][j][0].record()
                            call(v)
                            if timing[v]: timing[v][j][1].record()
                    graphs[v] = graph
                # Replay a graph captured with old routing after changing its inputs.
                for _ in range(max(3, args.warmup_graphs) if pattern == 'balanced' else 3): graphs[v].replay()
                torch.cuda.synchronize()
                errs = metrics(ys[v],expected)
                stock_error = None
                stock_equal = None
                if v == 'gc':
                    stock_equal = True
                    stock_output = ys[v].clone()
                elif stock_output is not None:
                    equal = torch.tensor(int(torch.equal(ys[v], stock_output)), device=device)
                    dist.all_reduce(equal, op=dist.ReduceOp.MIN)
                    stock_equal = bool(equal.item())
                    if v == 'll_fused_i':
                        stock_error = compare_split_to_stock(ys[v],stock_output)
                    else:
                        assert stock_equal, ('not bitwise equal to stock', tokens, pattern, v)
                results.append(dict(tokens=tokens,pattern=pattern,variant=v,accuracy=errs,
                    stock_bitwise_equal=stock_equal,stock_error=stock_error))
            if pattern == 'balanced' and os.environ.get('GC_MOE_LL_INTERNAL_TRACE') == '1':
                from gc_moe.common.ll_trace import TRACE_OFFSET, TRACE_BYTES, TRACE_CTAS, TRACE_SLOTS, EVENTS
                for v in variants:
                    graphs[v].replay()
                    torch.cuda.synchronize()
                    values = buffers[v].buffer[TRACE_OFFSET:TRACE_OFFSET + TRACE_BYTES].view(torch.int64).cpu().reshape(3, TRACE_CTAS, TRACE_SLOTS).tolist()
                    path = Path(args.output).with_suffix('')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Path(str(path) + f'_T{tokens}_{v}_rank{rank}_internal.json').write_text(json.dumps(dict(events=EVENTS, values=values)))
            if pattern == 'balanced' and os.environ.get('GC_MOE_CG1_INTERNAL_TRACE') == '1':
                from gc_moe.jit_kernels.impls.sm100_cg1_pool import get_pool_traces
                for v in variants:
                    if not v.startswith('ll_cg1'):continue
                    graphs[v].replay()
                    torch.cuda.synchronize()
                    records=get_pool_traces(buffers[v].buffer.data_ptr())
                    role_values=None
                    if os.environ.get('GC_MOE_LL_INTERNAL_TRACE')=='1':
                        role_values=buffers[v].buffer[TRACE_OFFSET:TRACE_OFFSET+TRACE_BYTES].view(torch.int64).cpu().reshape(3,TRACE_CTAS,TRACE_SLOTS).tolist()
                    path=Path(args.output).with_suffix('')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    Path(str(path)+f'_T{tokens}_{v}_rank{rank}_cg1_internal.json').write_text(json.dumps(dict(
                        events=['entry','allocated','first_TMA_queued','first_MMA','MMA_drained','TMEM_loaded','epilogue_done','exit'],records=records,role_values=role_values)))
            if pattern == 'balanced' and args.profile:
                for v in variants:
                    dist.barrier(); torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
                        graphs[v].replay()
                        torch.cuda.synchronize()
                    if rank == 0:
                        prof.export_chrome_trace(str(Path(args.output).with_suffix('')) + f'_{tokens}_{v}.trace.json')
            if pattern == 'balanced':
                samples = {v:[] for v in variants}
                local_samples = {v:[] for v in variants}
                for rep in range(args.repeats):
                    for v in variants[rep%len(variants):]+variants[:rep%len(variants)]:
                        dist.barrier(); torch.cuda.synchronize()
                        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record(); graphs[v].replay(); end.record(); end.synchronize()
                        elapsed = (sum(a.elapsed_time(b) for a,b in timing[v]) if timing[v] else start.elapsed_time(end))
                        local_samples[v].append(elapsed*1000/args.graph_calls)
                        us=torch.tensor(elapsed*1000/args.graph_calls,device=device)
                        dist.all_reduce(us,op=dist.ReduceOp.MAX)
                        samples[v].append(us.item())
                for v in variants:
                    item=dict(tokens=tokens,pattern=pattern,variant=v,latency_us=statistics.median(samples[v]),samples_us=samples[v])
                    results.append(item)
                    if rank==0: print('BENCH',json.dumps(item),flush=True)
                if args.output:
                    local_path=Path(args.output).with_suffix('.T'+str(tokens)+'.rank'+str(rank)+'.timing.json')
                    local_path.parent.mkdir(parents=True,exist_ok=True)
                    local_path.write_text(json.dumps(dict(rank=rank,tokens=tokens,graph_calls=args.graph_calls,
                        weight_rotations=args.weight_rotations,repeats=args.repeats,samples_us=local_samples,
                        scope='ExistingCPUelapsed savedbeforeexistingMAXreduce; no newGPUcalls/events/collectives/graphnodes.'),indent=2))
        if args.stress_replays:
            # Prepare reference cases before the asynchronous run. No host or
            # NCCL barrier is allowed between stage->replay->output snapshots.
            cases = []
            for step in range(args.stress_replays):
                sx = quantize(torch.randn((tokens,h),device=device,
                                           dtype=torch.bfloat16)*.2)
                si = torch.rand((tokens,e),device=device).topk(k,dim=-1).indices
                if step % 3 == 0:
                    si.fill_(-1)
                elif step % 3 == 1:
                    si = torch.arange(k,device=device)[None,:].expand(tokens,-1).contiguous()
                sp = torch.randn((tokens,k),device=device).softmax(-1)
                expected_step = reference(dequant(sx),si,sp,raw,shared,rank,world)
                cases.append((sx,si,sp,expected_step))
            stock_stress_outputs = None
            for v in variants:
                outputs = [torch.empty_like(ys[v]) for _ in cases]
                dist.barrier(); torch.cuda.synchronize()
                for step,(sx,si,sp,_) in enumerate(cases):
                    if rank == step % world:
                        torch.cuda._sleep(300_000)
                    stage(buffers[v],sx,si,sp,tokens,e,world,k,v)
                    graphs[v].replay()
                    outputs[step].copy_(ys[v])
                torch.cuda.synchronize()
                for step,(_,_,_,expected_step) in enumerate(cases):
                    errs = metrics(outputs[step],expected_step)
                    if stock_stress_outputs is not None and v != 'll_fused_i':
                        equal = torch.tensor(int(torch.equal(outputs[step], stock_stress_outputs[step])), device=device)
                        dist.all_reduce(equal, op=dist.ReduceOp.MIN)
                        assert bool(equal.item()), ('stress not bitwise equal to stock', tokens, v, step)
                    stock_error = (compare_split_to_stock(outputs[step],stock_stress_outputs[step])
                                   if v == 'll_fused_i' and stock_stress_outputs is not None else None)
                    results.append(dict(tokens=tokens,pattern='changing_input_skew',
                                        variant=v,step=step,accuracy=errs,stock_error=stock_error))
                if v == 'gc': stock_stress_outputs = outputs
                if rank == 0:
                    print('STRESS_PASS',tokens,v,len(cases),flush=True)
        dist.barrier()
        # Captured graphs retain their buffer/weight owners. Process lifetime
        # cleanup is intentional; do not destroy allocations still in graphs.
    if rank == 0:
        source_hashes = {str(p.relative_to(Path(__file__).resolve().parents[1])):
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((Path(__file__).resolve().parents[1] / 'gc_moe').rglob('*.py'))}
        out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(dict(args=vars(args),world=world,torch=torch.__version__,
            capability=torch.cuda.get_device_capability(),gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda, cutlass=importlib.metadata.version('nvidia-cutlass-dsl'),
            source_sha256=source_hashes,
            git_commit=git_output('rev-parse','HEAD'),
            git_status=git_output('status','--porcelain'),
            ll_environment={k:v for k,v in os.environ.items() if k.startswith('GC_MOE_LL_')},
            vmm_storage_proof=vmm_proof,
            results=results),indent=2))
    dist.destroy_process_group()


if __name__ == '__main__': main()
