"""Explicit lossless weight-storage experiment; no implicit operator cache.

The array-interface owner is retained by PyTorch's storage deleter, including
views. Each clone calls cuMemCreate for its own physical allocation. Cleanup
synchronizes that allocation's CUDA context before unmapping.
"""
import itertools
import weakref
from cuda.bindings import driver as cu
import torch
import triton
import triton.language as tl

_sequence=itertools.count()
_owners=weakref.WeakValueDictionary()
_closed_sequences=set()
_close_errors=[]

def _ok(result):
    status,*values=result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError('VMM: '+str(status))
    return values[0] if len(values)==1 else tuple(values)


class _DeviceBytes:
    def __init__(self,nbytes,compressed):
        self.ptr=None;self.mapped=False;self.handle=None;self.context=None
        self.context=_ok(cu.cuCtxGetCurrent())
        device=_ok(cu.cuCtxGetDevice())
        if compressed:
            supported=_ok(cu.cuDeviceGetAttribute(
                cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,device))
            if not supported:raise RuntimeError('generic compression unavailable')
        prop=cu.CUmemAllocationProp()
        prop.type=cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type=cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id=int(device)
        prop.allocFlags.compressionType=int(compressed)
        gran=int(_ok(cu.cuMemGetAllocationGranularity(prop,
            cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)))
        self.size=(nbytes+gran-1)//gran*gran
        self.ptr=_ok(cu.cuMemAddressReserve(self.size,0,0,0))
        self.handle=_ok(cu.cuMemCreate(self.size,prop,0))
        actual=_ok(cu.cuMemGetAllocationPropertiesFromHandle(self.handle))
        if actual.allocFlags.compressionType != int(compressed):
            raise RuntimeError('driver did not grant requested compression type')
        _ok(cu.cuMemMap(self.ptr,self.size,0,self.handle,0));self.mapped=True
        _ok(cu.cuMemRelease(self.handle));self.handle=None
        access=cu.CUmemAccessDesc()
        access.location.type=prop.location.type;access.location.id=int(device)
        access.flags=cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _ok(cu.cuMemSetAccess(self.ptr,self.size,[access],1))
        self.info={'sequence':next(_sequence),'device':int(device),'ptr':int(self.ptr),
            'payload_bytes':nbytes,'mapped_bytes':self.size,'granularity':gran,
            'compression_requested':int(compressed),
            'compression_granted':int(actual.allocFlags.compressionType)}
        _owners[self.info['sequence']]=self
        self.__cuda_array_interface__={'shape':(nbytes,),'typestr':'|u1',
            'data':(int(self.ptr),False),'version':3}

    def close(self):
        if self.ptr is None and self.handle is None:return
        pushed=False
        try:
            current=_ok(cu.cuCtxGetCurrent())
            if current != self.context:
                _ok(cu.cuCtxPushCurrent(self.context));pushed=True
            _ok(cu.cuCtxSynchronize())
            if self.mapped:
                _ok(cu.cuMemUnmap(self.ptr,self.size));self.mapped=False
            if self.ptr is not None:
                _ok(cu.cuMemAddressFree(self.ptr,self.size));self.ptr=None
            if self.handle is not None:
                _ok(cu.cuMemRelease(self.handle));self.handle=None
            if hasattr(self,'info'):
                _closed_sequences.add(self.info['sequence'])
        finally:
            if pushed:_ok(cu.cuCtxPopCurrent())

    def __del__(self):
        try:self.close()
        except Exception as error:
            # CUDA can already be torn down at interpreter exit. Preserve
            # errors during ordinary execution for the allocator probe.
            try:_close_errors.append(str(error))
            except Exception:pass


@triton.jit
def _copy_words(source,dest,n:tl.constexpr,B:tl.constexpr):
    offset=tl.program_id(0)*B+tl.arange(0,B)
    value=tl.load(source+offset,offset<n,other=0)
    tl.store(dest+offset,value,offset<n)


def storage_bytes(tensor):
    if tensor.device.type!='cuda' or tensor.numel()==0 or any(s<0 for s in tensor.stride()):
        raise ValueError('VMM weight experiment requires a nonempty CUDA tensor with positive strides')
    span=1+sum((n-1)*s for n,s in zip(tensor.shape,tensor.stride()))
    count=span*tensor.element_size()
    return torch.empty(0,device=tensor.device,dtype=torch.uint8).set_(
        tensor.untyped_storage(),tensor.storage_offset()*tensor.element_size(),(count,),(1,))


def clone_weight(tensor,*,compressed,verify=True):
    if tensor.device.type!='cuda' or tensor.device.index!=torch.cuda.current_device():
        raise ValueError('VMM weight cloning requires the current CUDA device')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('VMM allocation/copy must happen before graph capture')
    source=storage_bytes(tensor)
    if source.numel()%4 or source.data_ptr()%4:
        raise ValueError('weight span and address must be word aligned')
    owner=_DeviceBytes(source.numel(),compressed)
    raw=torch.as_tensor(owner,device=tensor.device)
    if raw.data_ptr()!=int(owner.ptr) or raw.dtype!=torch.uint8:
        raise RuntimeError('array interface made an unexpected copy')
    _copy_words[(triton.cdiv(source.numel()//4,4096),)](
        source.view(torch.int32),raw.view(torch.int32),source.numel()//4,B=4096)
    result=raw.view(tensor.dtype).as_strided(tuple(tensor.shape),tuple(tensor.stride()))
    if verify and not torch.equal(raw,source):
        raise RuntimeError('VMM weight storage is not byte identical')
    result._gc_vmm_info=dict(owner.info)
    return result


def owner_alive(sequence):
    return sequence in _owners


def owner_closed(sequence):
    return sequence in _closed_sequences


def close_errors():
    return list(_close_errors)
