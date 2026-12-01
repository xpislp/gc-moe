"""Cooperative dispatch/GEMM node followed by an ordered combine node."""
from cuda.bindings import driver as cu
from .gc_moe import _ChildGraph, _ok, _pin_failed_pair


class SplitGraph(_ChildGraph):
    def __init__(self, owner, binaries, arguments):
        if tuple(b.role for b in binaries) != (4, 5) or len(arguments) != 2:
            raise ValueError('split graph expects dispatch/GEMM and combine binaries')
        if not owner.primary_ctx_roles:
            raise ValueError('single worker requires the primary CUDA context')
        self.graph = self.executable = None
        self.kernels = []
        self.arguments = tuple(arguments)
        try:
            self.graph = _ok(cu.cuGraphCreate(0))
            dependencies = []
            for index, binary in enumerate(binaries):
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
                if index == 0:
                    active_clusters = _ok(cu.cuOccupancyMaxActiveClusters(function, config))
                    if binary.grid % 2 or binary.grid // 2 > active_clusters:
                        raise RuntimeError(f'cooperative grid needs {binary.grid // 2} resident clusters; device permits {active_clusters}')
                params = cu.CUgraphNodeParams()
                params.type = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
                params.kernel.kern, params.kernel.ctx = kernel, owner.primary_context
                params.kernel.gridDimX, params.kernel.gridDimY, params.kernel.gridDimZ = binary.grid, 1, 1
                params.kernel.blockDimX, params.kernel.blockDimY, params.kernel.blockDimZ = binary.threads, 1, 1
                params.kernel.sharedMemBytes = binary.smem_bytes
                params.kernel.kernelParams = arguments[index].pointer
                node = _ok(cu.cuGraphAddNode(self.graph, dependencies, None, len(dependencies), params))
                attr = cu.CUkernelNodeAttrValue()
                attr.clusterDim.x, attr.clusterDim.y, attr.clusterDim.z = 2, 1, 1
                _ok(cu.cuGraphKernelNodeSetAttribute(node,
                    cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, attr))
                if index == 0:
                    attr = cu.CUkernelNodeAttrValue()
                    attr.cooperative = 1
                    _ok(cu.cuGraphKernelNodeSetAttribute(node,
                        cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE, attr))
                dependencies = [node]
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
