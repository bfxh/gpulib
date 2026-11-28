//! CUDA（NVIDIA）后端：直接调用 CUDA driver API（`nvcuda.dll` / `libcuda.so.1`）。
//!
//! 这是独立 backend，不经过 Vulkan；kernel 用 PTX，buffer 用 CUDA device memory，
//! `Stream` 用 CUDA stream，`Event` 用 CUDA event。没有 nvcc 也能跑：PTX 由驱动 JIT。
//!
//! 当前只实现 compute 的最小闭环：buffer / PTX module / launch / stream / event。
//! 复杂 kernel、tensor core、CUDA graph、跨 API interop 后续再加。

use gpulib_core::{
    Buffer, BufferId, Caps, Device, Error, EventId, Kernel, KernelSource, PipelineId, Result, Stream,
};
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DEFAULT: u32 = 0;
const CU_STREAM_CAPTURE_MODE_GLOBAL: u32 = 0;

type CUdevice = i32;
type CUcontext = usize;
type CUmodule = usize;
type CUfunction = usize;
type CUstream = usize;
type CUevent = usize;
type CUgraph = usize;
type CUgraphExec = usize;

#[derive(Clone, Copy)]
struct GraphApi {
    stream_begin_capture: unsafe extern "C" fn(CUstream, u32) -> i32,
    stream_end_capture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> i32,
    instantiate_with_flags: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> i32,
    launch: unsafe extern "C" fn(CUgraphExec, CUstream) -> i32,
    exec_destroy: unsafe extern "C" fn(CUgraphExec) -> i32,
    graph_destroy: unsafe extern "C" fn(CUgraph) -> i32,
}

#[allow(non_snake_case)]
struct CuApi {
    _lib: Library,
    graph: Option<GraphApi>,
    cuInit: unsafe extern "C" fn(u32) -> i32,
    cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, i32) -> i32,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, i32, CUdevice) -> i32,
    cuCtxCreate_v2: unsafe extern "C" fn(*mut CUcontext, u32, CUdevice) -> i32,
    cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> i32,
    cuCtxDestroy_v2: unsafe extern "C" fn(CUcontext) -> i32,
    cuDriverGetVersion: unsafe extern "C" fn(*mut i32) -> i32,
    cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> i32,
    cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> i32,
    cuModuleUnload: unsafe extern "C" fn(CUmodule) -> i32,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut u64, usize) -> i32,
    cuMemFree_v2: unsafe extern "C" fn(u64) -> i32,
    cuMemcpyHtoD_v2: unsafe extern "C" fn(u64, *const c_void, usize) -> i32,
    cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, u64, usize) -> i32,
    cuStreamCreate: unsafe extern "C" fn(*mut CUstream, u32) -> i32,
    cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> i32,
    cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> i32,
    cuEventCreate: unsafe extern "C" fn(*mut CUevent, u32) -> i32,
    cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> i32,
    cuEventSynchronize: unsafe extern "C" fn(CUevent) -> i32,
    cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> i32,
    cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    cuGetErrorName: unsafe extern "C" fn(i32, *mut *const c_char) -> i32,
}

impl CuApi {
    fn load() -> Result<Self> {
        let name = if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        let lib = unsafe { Library::new(name) }
            .map_err(|e| Error::Backend(format!("加载 {name} 失败：{e}")))?;

        unsafe fn sym<T: Copy>(lib: &Library, name: &str) -> Result<T> {
            let s = lib
                .get::<T>(name.as_bytes())
                .map_err(|e| Error::Backend(format!("CUDA 符号 {name} 缺失：{e}")))?;
            Ok(*s)
        }

        unsafe fn load_graph(lib: &Library) -> std::result::Result<GraphApi, libloading::Error> {
            Ok(GraphApi {
                stream_begin_capture: *lib.get(b"cuStreamBeginCapture")?,
                stream_end_capture: *lib.get(b"cuStreamEndCapture")?,
                instantiate_with_flags: *lib.get(b"cuGraphInstantiateWithFlags")?,
                launch: *lib.get(b"cuGraphLaunch")?,
                exec_destroy: *lib.get(b"cuGraphExecDestroy")?,
                graph_destroy: *lib.get(b"cuGraphDestroy")?,
            })
        }

        // 图形符号缺失时不拖垮整个 CUDA 后端：老驱动仍可跑普通 launch，Graph 报 Unimplemented。
        let graph = unsafe { load_graph(&lib).ok() };

        // SAFETY: 只查符号，不调用；符号名来自 CUDA driver ABI。
        unsafe {
            Ok(Self {
                graph,
                cuInit: sym(&lib, "cuInit")?,
                cuDeviceGet: sym(&lib, "cuDeviceGet")?,
                cuDeviceGetName: sym(&lib, "cuDeviceGetName")?,
                cuCtxCreate_v2: sym(&lib, "cuCtxCreate_v2")?,
                cuCtxSetCurrent: sym(&lib, "cuCtxSetCurrent")?,
                cuCtxDestroy_v2: sym(&lib, "cuCtxDestroy_v2")?,
                cuDriverGetVersion: sym(&lib, "cuDriverGetVersion")?,
                cuModuleLoadData: sym(&lib, "cuModuleLoadData")?,
                cuModuleGetFunction: sym(&lib, "cuModuleGetFunction")?,
                cuModuleUnload: sym(&lib, "cuModuleUnload")?,
                cuMemAlloc_v2: sym(&lib, "cuMemAlloc_v2")?,
                cuMemFree_v2: sym(&lib, "cuMemFree_v2")?,
                cuMemcpyHtoD_v2: sym(&lib, "cuMemcpyHtoD_v2")?,
                cuMemcpyDtoH_v2: sym(&lib, "cuMemcpyDtoH_v2")?,
                cuStreamCreate: sym(&lib, "cuStreamCreate")?,
                cuStreamSynchronize: sym(&lib, "cuStreamSynchronize")?,
                cuStreamDestroy_v2: sym(&lib, "cuStreamDestroy_v2")?,
                cuEventCreate: sym(&lib, "cuEventCreate")?,
                cuEventRecord: sym(&lib, "cuEventRecord")?,
                cuEventSynchronize: sym(&lib, "cuEventSynchronize")?,
                cuEventDestroy_v2: sym(&lib, "cuEventDestroy_v2")?,
                cuLaunchKernel: sym(&lib, "cuLaunchKernel")?,
                cuGetErrorName: sym(&lib, "cuGetErrorName")?,
                _lib: lib,
            })
        }
    }

    fn check(&self, code: i32, what: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut name: *const c_char = std::ptr::null();
        unsafe { (self.cuGetErrorName)(code, &mut name) };
        let label = if name.is_null() {
            "?".to_string()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        Err(Error::Backend(format!("{what} 失败：CUDA {code} ({label})")))
    }
}

struct BufferRec {
    ptr: u64,
    len: usize,
}

struct PipelineRec {
    module: CUmodule,
    func: CUfunction,
    workgroup: [u32; 3],
}

/// CUDA 设备（一个逻辑 context + 一条默认 stream）。
pub struct CudaDevice {
    api: Arc<CuApi>,
    ctx: CUcontext,
    stream: CUstream,
    buffers: Mutex<HashMap<u64, BufferRec>>,
    pipelines: Mutex<HashMap<u64, PipelineRec>>,
    next_buffer: AtomicU64,
    next_pipeline: AtomicU64,
    name: String,
    caps: Caps,
}

impl CudaDevice {
    /// 创建 NVIDIA CUDA context。没有 `nvcuda` / 无 NVIDIA 设备时返回 `Unimplemented`。
    pub fn new() -> Result<Self> {
        let api = Arc::new(CuApi::load()?);
        unsafe { api.check((api.cuInit)(0), "cuInit")? };

        let mut dev: CUdevice = 0;
        unsafe { api.check((api.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")? };

        let mut ctx: CUcontext = 0;
        unsafe { api.check((api.cuCtxCreate_v2)(&mut ctx, 0, dev), "cuCtxCreate")? };
        unsafe { api.check((api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")? };

        let mut stream: CUstream = 0;
        unsafe {
            api.check(
                (api.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?
        };

        let mut name_buf = [0u8; 256];
        unsafe {
            api.check(
                (api.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, dev),
                "cuDeviceGetName",
            )?;
        }
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();

        let mut driver_version = 0i32;
        let _ = unsafe { (api.cuDriverGetVersion)(&mut driver_version) };

        let mut caps = Caps::default();
        caps.device_name = name;
        caps.api_version = format!("cuda/{driver_version}");
        caps.subgroup_ops = true;
        caps.subgroup_shuffle = true;
        caps.timestamp = false;
        caps.push_constants = true;
        caps.max_workgroup = [1024, 1024, 64];
        caps.max_dispatch = [u32::MAX, 65535, 65535];
        caps.max_storage_buffer_range = 1 << 30;
        caps.max_push_constant_size = 4096;
        caps.f16 = true;
        caps.bf16 = true;
        caps.int8_dot = true;
        caps.multi_queue = true;
        caps.timeline = true;
        caps.graph = api.graph.is_some();

        Ok(Self {
            api,
            ctx,
            stream,
            buffers: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
            next_buffer: AtomicU64::new(0),
            next_pipeline: AtomicU64::new(0),
            name: "cuda/nvidia".to_string(),
            caps,
        })
    }

    /// 创建具体的 `CudaStream`（不是 trait object），用于 CUDA Graph capture。
    pub fn create_cuda_stream(&self) -> Result<CudaStream<'_>> {
        CudaStream::new(self)
    }

    fn new_buffer_id(&self, rec: BufferRec) -> Buffer {
        let id = self.next_buffer.fetch_add(1, Ordering::Relaxed) + 1;
        let len = rec.len;
        self.buffers.lock().expect("buffers 锁").insert(id, rec);
        Buffer {
            id: BufferId(id),
            len,
        }
    }

    fn buffer_ptr(&self, buffer: Buffer) -> Result<u64> {
        self.buffers
            .lock()
            .expect("buffers 锁")
            .get(&buffer.id.0)
            .map(|r| r.ptr)
            .ok_or_else(|| Error::Invalid(format!("CUDA buffer {} 不存在", buffer.id.0)))
    }

    fn pipeline(&self, pipeline: PipelineId) -> Result<(CUfunction, [u32; 3])> {
        self.pipelines
            .lock()
            .expect("pipelines 锁")
            .get(&pipeline.0)
            .map(|p| (p.func, p.workgroup))
            .ok_or_else(|| Error::Invalid(format!("CUDA pipeline {} 不存在", pipeline.0)))
    }

    fn launch(
        &self,
        stream: CUstream,
        pipeline: PipelineId,
        buffers: &[Buffer],
        groups: [u32; 3],
    ) -> Result<()> {
        let (func, workgroup) = self.pipeline(pipeline)?;
        let mut vals: Vec<u64> = buffers
            .iter()
            .map(|&b| self.buffer_ptr(b))
            .collect::<Result<_>>()?;
        // cuLaunchKernel 的 kernelParams 是“指向每个参数值”的数组；
        // 这里每个参数都是一个 device ptr（u64），所以再取每项的地址。
        let mut params: Vec<*mut c_void> = vals
            .iter_mut()
            .map(|v| v as *mut u64 as *mut c_void)
            .collect();
        unsafe {
            self.api.check(
                (self.api.cuLaunchKernel)(
                    func,
                    groups[0],
                    groups[1],
                    groups[2],
                    workgroup[0],
                    workgroup[1],
                    workgroup[2],
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }
}

impl Device for CudaDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn caps(&self) -> Caps {
        self.caps.clone()
    }

    fn create_stream(&self) -> Result<Box<dyn Stream + '_>> {
        Ok(Box::new(self.create_cuda_stream()?))
    }

    fn create_buffer(&self, len: usize) -> Result<Buffer> {
        if len == 0 {
            return Err(Error::Invalid("CUDA buffer 长度不能为 0".into()));
        }
        let mut ptr = 0u64;
        unsafe {
            self.api
                .check((self.api.cuMemAlloc_v2)(&mut ptr, len), "cuMemAlloc")?
        };
        Ok(self.new_buffer_id(BufferRec { ptr, len }))
    }

    fn destroy_buffer(&self, buffer: Buffer) -> Result<()> {
        let rec = self
            .buffers
            .lock()
            .expect("buffers 锁")
            .remove(&buffer.id.0)
            .ok_or_else(|| Error::Invalid(format!("CUDA buffer {} 不存在", buffer.id.0)))?;
        unsafe { self.api.check((self.api.cuMemFree_v2)(rec.ptr), "cuMemFree") }
    }

    fn upload(&self, buffer: Buffer, data: &[u8]) -> Result<()> {
        let rec = self
            .buffers
            .lock()
            .expect("buffers 锁")
            .get(&buffer.id.0)
            .map(|r| (r.ptr, r.len))
            .ok_or_else(|| Error::Invalid(format!("CUDA buffer {} 不存在", buffer.id.0)))?;
        if data.len() > rec.1 {
            return Err(Error::Invalid(format!(
                "上传 {} 字节超过 buffer {} 字节",
                data.len(),
                rec.1
            )));
        }
        unsafe {
            self.api.check(
                (self.api.cuMemcpyHtoD_v2)(rec.0, data.as_ptr() as *const c_void, data.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    fn download(&self, buffer: Buffer) -> Result<Vec<u8>> {
        let rec = self
            .buffers
            .lock()
            .expect("buffers 锁")
            .get(&buffer.id.0)
            .map(|r| (r.ptr, r.len))
            .ok_or_else(|| Error::Invalid(format!("CUDA buffer {} 不存在", buffer.id.0)))?;
        let mut out = vec![0u8; rec.1];
        unsafe {
            self.api.check(
                (self.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, rec.0, rec.1),
                "cuMemcpyDtoH",
            )?
        };
        Ok(out)
    }

    fn compile(&self, kernel: &Kernel) -> Result<PipelineId> {
        let KernelSource::Ptx(ptx) = &kernel.source else {
            return Err(Error::Unimplemented(
                "CUDA compile：当前只接受 KernelSource::Ptx",
            ));
        };
        let image = CString::new(ptx.as_bytes())
            .map_err(|_| Error::Invalid("PTX 内含 NUL 字节".into()))?;
        let mut module: CUmodule = 0;
        unsafe {
            self.api.check(
                (self.api.cuModuleLoadData)(&mut module, image.as_ptr() as *const c_void),
                "cuModuleLoadData(PTX)",
            )?
        };
        let entry = CString::new(kernel.entry.as_bytes())
            .map_err(|_| Error::Invalid("entry 内含 NUL 字节".into()))?;
        let mut func: CUfunction = 0;
        unsafe {
            self.api.check(
                (self.api.cuModuleGetFunction)(&mut func, module, entry.as_ptr()),
                "cuModuleGetFunction",
            )?
        };
        let id = self.next_pipeline.fetch_add(1, Ordering::Relaxed) + 1;
        self.pipelines.lock().expect("pipelines 锁").insert(
            id,
            PipelineRec {
                module,
                func,
                workgroup: kernel.workgroup,
            },
        );
        Ok(PipelineId(id))
    }

    fn dispatch(&self, pipeline: PipelineId, buffers: &[Buffer], groups: [u32; 3]) -> Result<()> {
        self.launch(self.stream, pipeline, buffers, groups)
    }

    fn sync(&self) -> Result<()> {
        unsafe {
            self.api
                .check((self.api.cuStreamSynchronize)(self.stream), "cuStreamSynchronize")
        }
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuStreamSynchronize)(self.stream);
            for (_, rec) in self.buffers.lock().expect("buffers 锁").drain() {
                let _ = (self.api.cuMemFree_v2)(rec.ptr);
            }
            for (_, p) in self.pipelines.lock().expect("pipelines 锁").drain() {
                let _ = (self.api.cuModuleUnload)(p.module);
            }
            let _ = (self.api.cuStreamDestroy_v2)(self.stream);
            let _ = (self.api.cuCtxDestroy_v2)(self.ctx);
        }
    }
}

struct EventRec {
    event: CUevent,
}

/// CUDA stream。dispatch 立即 launch（CUDA 没有 Vulkan 那样的录制/提交分离），
/// `submit` 只负责在 stream 上记录一个 event。
pub struct CudaStream<'a> {
    dev: &'a CudaDevice,
    stream: CUstream,
    events: Mutex<HashMap<u64, EventRec>>,
    next_event: AtomicU64,
}

impl<'a> CudaStream<'a> {
    fn new(dev: &'a CudaDevice) -> Result<Self> {
        let mut stream: CUstream = 0;
        unsafe {
            dev.api.check(
                (dev.api.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?
        };
        Ok(Self {
            dev,
            stream,
            events: Mutex::new(HashMap::new()),
            next_event: AtomicU64::new(0),
        })
    }

    /// 开始在当前 stream 上捕获命令图。capture 期间 `dispatch` 不执行，只记录节点。
    pub fn begin_capture(&self) -> Result<()> {
        let graph = self
            .dev
            .api
            .graph
            .ok_or(Error::Unimplemented("CUDA Graph（驱动符号缺失）"))?;
        unsafe {
            self.dev.api.check(
                (graph.stream_begin_capture)(self.stream, CU_STREAM_CAPTURE_MODE_GLOBAL),
                "cuStreamBeginCapture",
            )
        }
    }

    /// 结束捕获并实例化，返回可重复 replay 的图。
    pub fn end_capture(&self) -> Result<CudaGraph<'_>> {
        let graph = self.end_capture_raw()?;
        self.instantiate_graph(graph)
    }

    /// 便捷写法：begin → `f()` → end/instantiate。
    ///
    /// `f` 里只应做 `dispatch`（以及同 stream 的 launch）；不要在里面 `sync` 或
    /// 开新的 capture。失败时会尽量销毁半成品图，不把驱动状态留在 capture 里。
    pub fn capture<F>(&self, f: F) -> Result<CudaGraph<'_>>
    where
        F: FnOnce() -> Result<()>,
    {
        self.begin_capture()?;
        let body = f();
        let graph = match self.end_capture_raw() {
            Ok(graph) => graph,
            Err(end_err) => {
                return match body {
                    Err(body_err) => Err(body_err),
                    Ok(()) => Err(end_err),
                };
            }
        };

        if let Err(body_err) = body {
            self.destroy_raw_graph(graph);
            return Err(body_err);
        }
        self.instantiate_graph(graph)
    }

    fn end_capture_raw(&self) -> Result<CUgraph> {
        let graph_api = self
            .dev
            .api
            .graph
            .ok_or(Error::Unimplemented("CUDA Graph（驱动符号缺失）"))?;
        let mut graph: CUgraph = 0;
        unsafe {
            self.dev.api.check(
                (graph_api.stream_end_capture)(self.stream, &mut graph),
                "cuStreamEndCapture",
            )?
        };
        if graph == 0 {
            return Err(Error::Backend("cuStreamEndCapture 返回空 graph".into()));
        }
        Ok(graph)
    }

    fn instantiate_graph(&self, graph: CUgraph) -> Result<CudaGraph<'_>> {
        let graph_api = self
            .dev
            .api
            .graph
            .ok_or(Error::Unimplemented("CUDA Graph（驱动符号缺失）"))?;
        let mut exec: CUgraphExec = 0;
        let result = unsafe {
            self.dev.api.check(
                (graph_api.instantiate_with_flags)(&mut exec, graph, 0),
                "cuGraphInstantiateWithFlags",
            )
        };
        if let Err(err) = result {
            self.destroy_raw_graph(graph);
            return Err(err);
        }
        Ok(CudaGraph {
            api: Arc::clone(&self.dev.api),
            graph,
            exec,
            _dev: PhantomData,
        })
    }

    fn destroy_raw_graph(&self, graph: CUgraph) {
        if let Some(graph_api) = self.dev.api.graph {
            unsafe {
                let _ = (graph_api.graph_destroy)(graph);
            }
        }
    }
}

/// 捕获后的 CUDA 命令图。持有 `CUgraph` + `CUgraphExec`，可重复 replay。
///
/// 生命周期绑定到捕获它的 `CudaDevice`：graph 的销毁必须发生在 context 之前。
pub struct CudaGraph<'a> {
    api: Arc<CuApi>,
    graph: CUgraph,
    exec: CUgraphExec,
    _dev: PhantomData<&'a CudaDevice>,
}

impl CudaGraph<'_> {
    /// 在指定 stream 上 replay。图里的 buffer 地址/参数在 capture 时已经固定；
    /// 换 buffer 地址需要重新 capture。
    pub fn replay(&self, stream: &CudaStream<'_>) -> Result<()> {
        let graph_api = self
            .api
            .graph
            .ok_or(Error::Unimplemented("CUDA Graph（驱动符号缺失）"))?;
        unsafe {
            self.api.check(
                (graph_api.launch)(self.exec, stream.stream),
                "cuGraphLaunch",
            )
        }
    }

    /// 在设备默认 stream 上 replay。
    pub fn replay_default(&self, dev: &CudaDevice) -> Result<()> {
        let graph_api = self
            .api
            .graph
            .ok_or(Error::Unimplemented("CUDA Graph（驱动符号缺失）"))?;
        unsafe {
            self.api
                .check((graph_api.launch)(self.exec, dev.stream), "cuGraphLaunch")
        }
    }
}

impl Drop for CudaGraph<'_> {
    fn drop(&mut self) {
        if let Some(graph_api) = self.api.graph {
            unsafe {
                let _ = (graph_api.exec_destroy)(self.exec);
                let _ = (graph_api.graph_destroy)(self.graph);
            }
        }
    }
}

impl Stream for CudaStream<'_> {
    fn dispatch(&self, pipeline: PipelineId, buffers: &[Buffer], groups: [u32; 3]) -> Result<()> {
        self.dev.launch(self.stream, pipeline, buffers, groups)
    }

    fn submit(&self) -> Result<EventId> {
        let mut event: CUevent = 0;
        unsafe {
            self.dev.api.check(
                (self.dev.api.cuEventCreate)(&mut event, CU_EVENT_DEFAULT),
                "cuEventCreate",
            )?;
            self.dev.api.check(
                (self.dev.api.cuEventRecord)(event, self.stream),
                "cuEventRecord",
            )?;
        }
        let id = self.next_event.fetch_add(1, Ordering::Relaxed) + 1;
        self.events
            .lock()
            .expect("events 锁")
            .insert(id, EventRec { event });
        Ok(EventId(id))
    }

    fn wait(&self, event: EventId) -> Result<()> {
        let rec = self
            .events
            .lock()
            .expect("events 锁")
            .remove(&event.0)
            .ok_or_else(|| Error::Invalid(format!("CUDA event {} 不存在", event.0)))?;
        unsafe {
            self.dev
                .api
                .check((self.dev.api.cuEventSynchronize)(rec.event), "cuEventSynchronize")?;
            self.dev
                .api
                .check((self.dev.api.cuEventDestroy_v2)(rec.event), "cuEventDestroy")?;
        }
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        unsafe {
            self.dev.api.check(
                (self.dev.api.cuStreamSynchronize)(self.stream),
                "cuStreamSynchronize(stream)",
            )
        }
    }
}

impl Drop for CudaStream<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.dev.api.cuStreamSynchronize)(self.stream);
            for (_, rec) in self.events.lock().expect("events 锁").drain() {
                let _ = (self.dev.api.cuEventDestroy_v2)(rec.event);
            }
            let _ = (self.dev.api.cuStreamDestroy_v2)(self.stream);
        }
    }
}
