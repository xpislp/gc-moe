"""One cooperative cluster grid, sharing the existing graph lifetime owner."""
from cuda.bindings import driver as cu
from .gc_moe import _ChildGraph, _ok, _pin_failed_pair


class SingleGraph(_ChildGraph):
    def __init__(self, owner, binaries, arguments):
        if len(binaries) != 1 or binaries[0].role != 4 or len(arguments) != 1:
            raise ValueError('single graph expects one cooperative worker')
        if not owner.primary_ctx_roles:
            raise ValueError('single worker requires the primary CUDA context')
        self.graph = self.executable = None
        self.kernels = []
        self.arguments = tuple(arguments)
        binary = binaries[0]
        try:
            loaded = owner._get_loaded_kernel(binary)
            self.kernels.append(loaded)
            kernel = loaded.kernel
            _ok(cu.cuKernelSetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                binary.smem_bytes, kernel, owner.device))
            function = _ok(cu.cuKernelGetFunction(kernel))
            config = cu.CUlaunchConfig()
            config.gridDimX, config.gridDimY, config.gridDimZ = binary.grid, 1, 1
            config.blockDimX, config.blockDimY, config.blockDimZ = binary.threads, 1, 1
            config.sharedMemBytes = binary.smem_bytes
            cluster = cu.CUlaunchAttribute()
            cluster.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            cluster.value.clusterDim.x, cluster.value.clusterDim.y, cluster.value.clusterDim.z = 2, 1, 1
            cooperative = cu.CUlaunchAttribute()
            cooperative.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            cooperative.value.cooperative = 1
            config.attrs = [cluster, cooperative]
            config.numAttrs = 2
            active_clusters = _ok(cu.cuOccupancyMaxActiveClusters(function, config))
            if binary.grid % 2 or binary.grid // 2 > active_clusters:
                raise RuntimeError(f'cooperative grid needs {binary.grid // 2} resident clusters; device permits {active_clusters}')
            self.graph = _ok(cu.cuGraphCreate(0))
            params = cu.CUgraphNodeParams()
            params.type = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
            params.kernel.kern, params.kernel.ctx = kernel, owner.primary_context
            params.kernel.gridDimX, params.kernel.gridDimY, params.kernel.gridDimZ = binary.grid, 1, 1
            params.kernel.blockDimX, params.kernel.blockDimY, params.kernel.blockDimZ = binary.threads, 1, 1
            params.kernel.sharedMemBytes = binary.smem_bytes
            params.kernel.kernelParams = arguments[0].pointer
            node = _ok(cu.cuGraphAddNode(self.graph, [], None, 0, params))
            attr = cu.CUkernelNodeAttrValue()
            attr.clusterDim.x, attr.clusterDim.y, attr.clusterDim.z = 2, 1, 1
            _ok(cu.cuGraphKernelNodeSetAttribute(node,
                cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, attr))
            attr = cu.CUkernelNodeAttrValue()
            attr.cooperative = 1
            _ok(cu.cuGraphKernelNodeSetAttribute(node,
                cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE, attr))
            self.instantiate()
        except Exception:
            try:
                self.close()
            except Exception:
                owner._failed_children.append(self)
                owner._state = 'failed'
                _pin_failed_pair(owner)
                raise
            raise
