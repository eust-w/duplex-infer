//! The few functions of CUDA, its compiler and its matrix library that are needed, found when the program runs, so that it
//! can be built, and used without a GPU, where there is no CUDA.
//!
//! All that is unsafe about them is in this file: memory is freed when a [`Memory`] goes, but nobody checks that kernels stay within it.
use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::rc::Rc;

use libloading::Library;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cannot load {0}: {1}")]
    Library(&'static str, libloading::Error),
    #[error("{function} failed: {code}")]
    Call { function: &'static str, code: c_int },
    #[error("cannot compile the kernels: {0}")]
    Kernels(String),
    #[error("{0} bytes of GPU memory are wanted, and {1} are free")]
    Memory(usize, usize),
}

type Pointer = *mut c_void;
type Address = u64;

macro_rules! functions {
    ($name:ident, $what:literal, [$($file:literal),+], { $($function:ident = $symbol:literal: fn($($arg:ty),*);)+ }) => {
        struct $name { $($function: unsafe extern "C" fn($($arg),*) -> c_int,)+ _library: Library }

        impl $name {
            fn load() -> Result<Self, Error> {
                let mut found = Err(Error::Library($what, libloading::Error::DlOpenUnknown));
                for file in [$($file),+] {
                    // SAFETY: these are NVIDIA's libraries, whose initializers have no requirements.
                    found = unsafe { Library::new(file) }.map_err(|e| Error::Library($what, e));
                    if found.is_ok() { break; }
                }
                let library = found?;
                // SAFETY: the signatures are those in the headers of CUDA 13.2, and the library is kept as long as they are.
                unsafe { Ok(Self { $($function: *library.get($symbol).map_err(|e| Error::Library($what, e))?,)+ _library: library }) }
            }
        }
    };
}

functions!(Driver, "the NVIDIA driver", ["libcuda.so.1"], {
    init = b"cuInit\0": fn(c_uint);
    attribute = b"cuDeviceGetAttribute\0": fn(*mut c_int, c_int, c_int);
    retain = b"cuDevicePrimaryCtxRetain\0": fn(*mut Pointer, c_int);
    set_current = b"cuCtxSetCurrent\0": fn(Pointer);
    free_memory = b"cuMemGetInfo_v2\0": fn(*mut usize, *mut usize);
    alloc = b"cuMemAlloc_v2\0": fn(*mut Address, usize);
    free = b"cuMemFree_v2\0": fn(Address);
    host_alloc = b"cuMemHostAlloc\0": fn(*mut Pointer, usize, c_uint);
    host_free = b"cuMemFreeHost\0": fn(Pointer);
    download = b"cuMemcpyDtoH_v2\0": fn(Pointer, Address, usize);
    upload_later = b"cuMemcpyHtoDAsync_v2\0": fn(Address, *const c_void, usize, Pointer);
    download_later = b"cuMemcpyDtoHAsync_v2\0": fn(Pointer, Address, usize, Pointer);
    load = b"cuModuleLoadData\0": fn(*mut Pointer, *const c_void);
    function = b"cuModuleGetFunction\0": fn(*mut Pointer, Pointer, *const c_char);
    stream = b"cuStreamCreate\0": fn(*mut Pointer, c_uint);
    begin = b"cuStreamBeginCapture_v2\0": fn(Pointer, c_int);
    end = b"cuStreamEndCapture\0": fn(Pointer, *mut Pointer);
    instantiate = b"cuGraphInstantiateWithFlags\0": fn(*mut Pointer, Pointer, c_uint);
    replay = b"cuGraphLaunch\0": fn(Pointer, Pointer);
    destroy = b"cuGraphDestroy\0": fn(Pointer);
    destroy_exec = b"cuGraphExecDestroy\0": fn(Pointer);
    synchronize = b"cuStreamSynchronize\0": fn(Pointer);
    event = b"cuEventCreate\0": fn(*mut Pointer, c_uint);
    record = b"cuEventRecord\0": fn(Pointer, Pointer);
    wait = b"cuEventSynchronize\0": fn(Pointer);
    launch = b"cuLaunchKernel\0": fn(Pointer, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Pointer, *mut Pointer, *mut Pointer);
});

functions!(Compiler, "NVRTC", ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"], {
    create = b"nvrtcCreateProgram\0": fn(*mut Pointer, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char);
    compile = b"nvrtcCompileProgram\0": fn(Pointer, c_int, *const *const c_char);
    log_size = b"nvrtcGetProgramLogSize\0": fn(Pointer, *mut usize);
    log = b"nvrtcGetProgramLog\0": fn(Pointer, *mut c_char);
    size = b"nvrtcGetCUBINSize\0": fn(Pointer, *mut usize);
    get = b"nvrtcGetCUBIN\0": fn(Pointer, *mut c_char);
    destroy = b"nvrtcDestroyProgram\0": fn(*mut Pointer);
});

functions!(Blas, "cuBLAS", ["libcublas.so.13", "libcublas.so.12", "libcublas.so"], {
    create = b"cublasCreate_v2\0": fn(*mut Pointer);
    set_stream = b"cublasSetStream_v2\0": fn(Pointer, Pointer);
    multiply = b"cublasGemmEx\0": fn(Pointer, c_int, c_int, c_int, c_int, c_int, *const f32, Address, c_int, c_int, Address, c_int, c_int, *const f32, Address, c_int, c_int, c_int, c_int);
});

const BFLOAT16: c_int = 14; // CUDA_R_16BF
const IN_FLOAT32: c_int = 68; // CUBLAS_COMPUTE_32F

fn check(function: &'static str, code: c_int) -> Result<(), Error> {
    if code == 0 { Ok(()) } else { Err(Error::Call { function, code }) }
}

struct Inner {
    driver: Driver,
    blas: Blas,
    handle: Pointer,
    stream: Pointer,
    /// The first call that failed since [`Gpu::check`] was last asked.
    failed: Cell<Option<(&'static str, c_int)>>,
}

/// A GPU with one queue of work. Stays with the thread that made it.
#[derive(Clone)]
pub struct Gpu(Rc<Inner>);

/// A kernel.
#[derive(Clone, Copy)]
pub struct Kernel(Pointer);

/// GPU memory.
pub struct Memory {
    gpu: Gpu,
    pub at: Address,
    pub size: usize,
}

/// Host memory that the GPU can read and write by itself.
pub struct Pinned<T> {
    gpu: Gpu,
    at: *mut T,
    len: usize,
}

/// A place in the queue.
pub struct Mark {
    gpu: Gpu,
    event: Pointer,
}

/// Work that was recorded. What it uses must not be freed as long as it is replayed.
pub struct Recording {
    gpu: Gpu,
    graph: Pointer,
}

/// A matrix in row-major order, given by its address and how far its rows are apart.
#[derive(Clone, Copy)]
pub struct Rows(pub Address, pub usize);

impl Gpu {
    pub fn new(number: c_int) -> Result<Self, Error> {
        let (driver, blas) = (Driver::load()?, Blas::load()?);
        let (mut context, mut stream, mut handle) = (null_mut(), null_mut(), null_mut());
        // SAFETY: called in the order that CUDA asks for, with places for the results that outlive the calls.
        unsafe {
            check("cuInit", (driver.init)(0))?;
            check("cuDevicePrimaryCtxRetain", (driver.retain)(&mut context, number))?;
            check("cuCtxSetCurrent", (driver.set_current)(context))?;
            check("cuStreamCreate", (driver.stream)(&mut stream, 1))?;
            check("cublasCreate", (blas.create)(&mut handle))?;
            check("cublasSetStream", (blas.set_stream)(handle, stream))?;
        }
        Ok(Self(Rc::new(Inner { driver, blas, handle, stream, failed: Cell::new(None) })))
    }

    /// Work is queued without waiting, so what goes wrong with it is only noted; this tells.
    pub fn check(&self) -> Result<(), Error> {
        match self.0.failed.take() {
            Some((function, code)) => Err(Error::Call { function, code }),
            None => Ok(()),
        }
    }

    fn note(&self, function: &'static str, code: c_int) {
        if code != 0 && self.0.failed.get().is_none() {
            self.0.failed.set(Some((function, code)));
        }
    }

    pub fn free_memory(&self) -> Result<usize, Error> {
        let (mut free, mut all) = (0, 0);
        // SAFETY: both places are valid.
        check("cuMemGetInfo", unsafe { (self.0.driver.free_memory)(&mut free, &mut all) })?;
        Ok(free)
    }

    pub fn alloc(&self, size: usize) -> Result<Memory, Error> {
        let free = self.free_memory()?;
        let mut at = 0;
        // SAFETY: the place for the address is valid.
        let code = unsafe { (self.0.driver.alloc)(&mut at, size.max(1)) };
        if code == 2 {
            return Err(Error::Memory(size, free));
        }
        check("cuMemAlloc", code)?;
        Ok(Memory { gpu: self.clone(), at, size })
    }

    pub fn pinned<T: Copy + Default>(&self, len: usize) -> Result<Pinned<T>, Error> {
        let mut at = null_mut();
        // SAFETY: the place for the pointer is valid.
        check("cuMemHostAlloc", unsafe { (self.0.driver.host_alloc)(&mut at, (len * size_of::<T>()).max(1), 0) })?;
        let at = at.cast::<T>();
        for i in 0..len {
            // SAFETY: there is room for ``len`` of them, and CUDA aligns to pages.
            unsafe { at.add(i).write(T::default()) };
        }
        Ok(Pinned { gpu: self.clone(), at, len })
    }

    pub fn mark(&self) -> Result<Mark, Error> {
        let mut event = null_mut();
        // SAFETY: the place for the event is valid.
        check("cuEventCreate", unsafe { (self.0.driver.event)(&mut event, 0) })?;
        Ok(Mark { gpu: self.clone(), event })
    }

    /// Compiles kernels for this GPU, with macros set, and returns those with the given names.
    pub fn compile<const N: usize>(
        &self,
        source: &str,
        macros: &[(&str, String)],
        names: [&'static CStr; N],
    ) -> Result<[Kernel; N], Error> {
        let compiler = Compiler::load()?;
        let mut version = [0; 2];
        for (part, which) in version.iter_mut().zip([75, 76]) {
            // SAFETY: the place for the number is valid.
            check("cuDeviceGetAttribute", unsafe { (self.0.driver.attribute)(part, which, 0) })?;
        }
        let mut options = vec![format!("--gpu-architecture=sm_{}{}", version[0], version[1]), "-std=c++17".into()];
        options.extend(macros.iter().map(|(name, value)| format!("-D{name}={value}")));
        let text = |s: &str| CString::new(s).map_err(|e| Error::Kernels(e.to_string()));
        let options: Vec<CString> = options.iter().map(|o| text(o)).collect::<Result<_, _>>()?;
        let pointers: Vec<_> = options.iter().map(|o| o.as_ptr()).collect();
        let (source, name) = (text(source)?, text("kernels.cu")?);
        let mut program = null_mut();
        // SAFETY: strings end with 0 and outlive the calls; buffers have the sizes that the compiler said.
        let code = unsafe {
            check("nvrtcCreateProgram", (compiler.create)(&mut program, source.as_ptr(), name.as_ptr(), 0, null(), null()))?;
            let compiled = (compiler.compile)(program, pointers.len() as c_int, pointers.as_ptr());
            if compiled != 0 {
                let mut size = 0;
                check("nvrtcGetProgramLogSize", (compiler.log_size)(program, &mut size))?;
                let mut log = vec![0u8; size];
                check("nvrtcGetProgramLog", (compiler.log)(program, log.as_mut_ptr().cast()))?;
                return Err(Error::Kernels(String::from_utf8_lossy(&log).trim_end_matches('\0').into()));
            }
            let mut size = 0;
            check("nvrtcGetCUBINSize", (compiler.size)(program, &mut size))?;
            let mut code = vec![0u8; size];
            check("nvrtcGetCUBIN", (compiler.get)(program, code.as_mut_ptr().cast()))?;
            check("nvrtcDestroyProgram", (compiler.destroy)(&mut program))?;
            code
        };
        let mut module = null_mut();
        // SAFETY: ``code`` is what the compiler made. The module is never unloaded, so its kernels stay valid.
        check("cuModuleLoadData", unsafe { (self.0.driver.load)(&mut module, code.as_ptr().cast()) })?;
        let mut kernels = [Kernel(null_mut()); N];
        for (kernel, name) in kernels.iter_mut().zip(names) {
            // SAFETY: the module is valid, and the name ends with 0.
            check("cuModuleGetFunction", unsafe { (self.0.driver.function)(&mut kernel.0, module, name.as_ptr()) })?;
        }
        Ok(kernels)
    }

    /// Queues a kernel with so many blocks. Arguments of any type go in as the lower bits of 64.
    pub fn launch(&self, kernel: Kernel, blocks: (usize, usize), threads: usize, args: &[u64]) {
        if blocks.0 * blocks.1 == 0 {
            return;
        }
        let mut pointers: [Pointer; 16] = [null_mut(); 16];
        for (pointer, arg) in pointers.iter_mut().zip(args) {
            *pointer = std::ptr::from_ref(arg).cast_mut().cast();
        }
        // SAFETY: CUDA copies the arguments before it returns, and reads as many as the kernel has.
        let code = unsafe {
            let (x, y, threads) = (blocks.0 as c_uint, blocks.1 as c_uint, threads as c_uint);
            (self.0.driver.launch)(kernel.0, x, y, 1, threads, 1, 1, 0, self.0.stream, pointers.as_mut_ptr(), null_mut())
        };
        self.note("cuLaunchKernel", code);
    }

    /// Queues out[n x outs] = x[n x ins] w, where w is [ins x outs], or [outs x ins] if turned.
    pub fn multiply(&self, (n, ins, outs): (usize, usize, usize), x: Rows, w: Address, turned: bool, out: Rows) {
        if n == 0 {
            return;
        }
        let (one, zero) = (1f32, 0f32);
        let [n, k, m, x_wide, out_wide] = [n, ins, outs, x.1, out.1].map(|v| v as c_int);
        // cuBLAS has columns where there are rows here, so it computes out' = w' x'.
        // SAFETY: the scalars are read before the call returns.
        let code = unsafe {
            let (t, b, w_wide) = (c_int::from(turned), BFLOAT16, if turned { k } else { m });
            (self.0.blas.multiply)(
                self.0.handle,
                t,
                0,
                m,
                n,
                k,
                &one,
                w,
                b,
                w_wide,
                x.0,
                b,
                x_wide,
                &zero,
                out.0,
                b,
                out_wide,
                IN_FLOAT32,
                -1,
            )
        };
        self.note("cublasGemmEx", code);
    }

    /// Records what `work` queues, instead of doing it. All of it can then be queued at once, any number of times.
    pub fn record(&self, work: impl FnOnce()) -> Result<Recording, Error> {
        let (driver, stream) = (&self.0.driver, self.0.stream);
        let (mut graph, mut ready) = (null_mut(), null_mut());
        // SAFETY: the stream is valid, and so are the places for the results. 1: only this thread is recorded.
        unsafe {
            check("cuStreamBeginCapture", (driver.begin)(stream, 1))?;
            work();
            check("cuStreamEndCapture", (driver.end)(stream, &mut graph))?;
            let code = (driver.instantiate)(&mut ready, graph, 0);
            (driver.destroy)(graph);
            check("cuGraphInstantiate", code)?;
        }
        self.check()?;
        Ok(Recording { gpu: self.clone(), graph: ready })
    }

    /// Waits for all that was queued.
    pub fn synchronize(&self) -> Result<(), Error> {
        // SAFETY: the stream is valid.
        check("cuStreamSynchronize", unsafe { (self.0.driver.synchronize)(self.0.stream) })?;
        self.check()
    }
}

impl Memory {
    /// Copies bytes there, and waits. A plain copy might return while the last of them are on their way, and what is queued next
    /// would not wait for them.
    pub fn write(&self, data: &[u8]) -> Result<(), Error> {
        assert!(data.len() <= self.size, "{} bytes into {}", data.len(), self.size);
        // SAFETY: both ranges are valid for that many bytes.
        let (driver, stream) = (&self.gpu.0.driver, self.gpu.0.stream);
        check("cuMemcpyHtoDAsync", unsafe { (driver.upload_later)(self.at, data.as_ptr().cast(), data.len(), stream) })?;
        self.gpu.synchronize()
    }

    pub fn read(&self, data: &mut [u8]) -> Result<(), Error> {
        assert!(data.len() <= self.size, "{} bytes from {}", data.len(), self.size);
        // SAFETY: both ranges are valid for that many bytes.
        check("cuMemcpyDtoH", unsafe { (self.gpu.0.driver.download)(data.as_mut_ptr().cast(), self.at, data.len()) })
    }

    /// Queues a copy of the first ``n`` values. They must not change until the queue is past it.
    pub fn write_later<T>(&self, from: &Pinned<T>, n: usize) {
        let size = n * size_of::<T>();
        assert!(n <= from.len && size <= self.size, "{size} bytes into {}", self.size);
        // SAFETY: both ranges are valid for that many bytes.
        let code = unsafe { (self.gpu.0.driver.upload_later)(self.at, from.at.cast(), size, self.gpu.0.stream) };
        self.gpu.note("cuMemcpyHtoDAsync", code);
    }

    /// Queues a copy of the ``n`` values from ``first`` on to the place ``at``, to be read when the queue is past it.
    pub fn read_later<T>(&self, first: usize, n: usize, to: &Pinned<T>, at: usize) {
        let (from, size) = (first * size_of::<T>(), n * size_of::<T>());
        assert!(at + n <= to.len && from + size <= self.size, "{size} bytes at {from} from {}", self.size);
        // SAFETY: both ranges are valid for that many bytes.
        let code =
            unsafe { (self.gpu.0.driver.download_later)(to.at.add(at).cast(), self.at + from as u64, size, self.gpu.0.stream) };
        self.gpu.note("cuMemcpyDtoHAsync", code);
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: allocated by cuMemAlloc and freed once. CUDA waits for work that uses it.
        unsafe { (self.gpu.0.driver.free)(self.at) };
    }
}

impl<T> std::ops::Deref for Pinned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: ``new`` has written all ``len`` values.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl<T> std::ops::DerefMut for Pinned<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and ``self`` is borrowed for as long.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        // SAFETY: allocated by cuMemHostAlloc and freed once.
        unsafe { (self.gpu.0.driver.host_free)(self.at.cast()) };
    }
}

impl Recording {
    pub fn replay(&self) {
        // SAFETY: graph and stream are valid.
        let code = unsafe { (self.gpu.0.driver.replay)(self.graph, self.gpu.0.stream) };
        self.gpu.note("cuGraphLaunch", code);
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        // SAFETY: made by cuGraphInstantiate and destroyed once. CUDA waits until it is no longer in use.
        unsafe { (self.gpu.0.driver.destroy_exec)(self.graph) };
    }
}

impl Mark {
    /// Moves it to the end of the queue.
    pub fn set(&self) {
        // SAFETY: event and stream are valid.
        let code = unsafe { (self.gpu.0.driver.record)(self.event, self.gpu.0.stream) };
        self.gpu.note("cuEventRecord", code);
    }

    /// Waits until the queue is past it.
    pub fn wait(&self) -> Result<(), Error> {
        // SAFETY: the event is valid.
        check("cuEventSynchronize", unsafe { (self.gpu.0.driver.wait)(self.event) })?;
        self.gpu.check()
    }
}
