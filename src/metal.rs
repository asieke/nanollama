//! Zero-dependency bare-metal Apple Metal GPU runtime via direct Objective-C ABI FFI.
//!
//! Links only system `Metal.framework`, `Foundation.framework`, and `/usr/lib/libobjc.A.dylib`.
//! Provides zero-copy `mmap` -> `MTLBuffer` binding (`newBufferWithBytesNoCopy`),
//! pre-cached Objective-C selectors, `AutoreleasePool` RAII guards, `commandBufferWithUnretainedReferences`,
//! and GPU timestamp profiling (`GPUStartTime` / `GPUEndTime`).

#![cfg(target_os = "macos")]
#![allow(dead_code)]

use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::marker::PhantomData;
use std::ptr::NonNull;

pub type Id = *mut c_void;
pub type Sel = *mut c_void;

pub const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
pub const MTL_RESOURCE_STORAGE_MODE_PRIVATE: usize = 2 << 4;
pub const MTL_RESOURCE_HAZARD_TRACKING_UNTRACKED: usize = 1 << 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MtlSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MtlSize {
    #[inline(always)]
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {}

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_release(obj: Id);
    fn objc_retain(obj: Id) -> Id;
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[inline(always)]
fn sel(name: &[u8]) -> Sel {
    debug_assert_eq!(*name.last().unwrap(), 0);
    unsafe { sel_registerName(name.as_ptr().cast()) }
}

#[inline(always)]
unsafe fn msg0_id(obj: Id, s: Sel) -> Id {
    let f: extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg0_void(obj: Id, s: Sel) {
    let f: extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg0_usize(obj: Id, s: Sel) -> usize {
    let f: extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg0_f64(obj: Id, s: Sel) -> f64 {
    let f: extern "C" fn(Id, Sel) -> f64 = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg0_cstr(obj: Id, s: Sel) -> *const c_char {
    let f: extern "C" fn(Id, Sel) -> *const c_char =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg1_id_id(obj: Id, s: Sel, a0: Id) -> Id {
    let f: extern "C" fn(Id, Sel, Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0)
}

#[inline(always)]
unsafe fn msg1_id_void(obj: Id, s: Sel, a0: Id) {
    let f: extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0)
}

#[inline(always)]
unsafe fn msg1_bool_void(obj: Id, s: Sel, a0: bool) {
    let f: extern "C" fn(Id, Sel, bool) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0)
}

#[inline(always)]
unsafe fn msg1_long_bool(obj: Id, s: Sel, a0: isize) -> bool {
    let f: extern "C" fn(Id, Sel, isize) -> bool =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0)
}

#[inline(always)]
unsafe fn msg1_usize_void(obj: Id, s: Sel, a0: usize) {
    let f: extern "C" fn(Id, Sel, usize) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0)
}

#[inline(always)]
unsafe fn msg1_cstr_id(obj: Id, s: Sel, a0: *const c_char) -> Id {
    let f: extern "C" fn(Id, Sel, *const c_char) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0)
}

#[inline(always)]
unsafe fn msg2_usize_usize_id(obj: Id, s: Sel, a0: usize, a1: usize) -> Id {
    let f: extern "C" fn(Id, Sel, usize, usize) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1)
}

#[inline(always)]
unsafe fn msg2_usize_usize_void(obj: Id, s: Sel, a0: usize, a1: usize) {
    let f: extern "C" fn(Id, Sel, usize, usize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1)
}

#[inline(always)]
unsafe fn msg2_id_err_id(obj: Id, s: Sel, a0: Id, err: *mut Id) -> Id {
    let f: extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, err)
}

#[inline(always)]
unsafe fn msg3_id_id_err_id(obj: Id, s: Sel, a0: Id, a1: Id, err: *mut Id) -> Id {
    let f: extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1, err)
}

#[inline(always)]
unsafe fn msg3_ptr_usize_usize_id(
    obj: Id,
    s: Sel,
    a0: *const c_void,
    a1: usize,
    a2: usize,
) -> Id {
    let f: extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1, a2)
}

#[inline(always)]
unsafe fn msg4_ptr_usize_usize_id_id(
    obj: Id,
    s: Sel,
    a0: *mut c_void,
    a1: usize,
    a2: usize,
    a3: Id,
) -> Id {
    let f: extern "C" fn(Id, Sel, *mut c_void, usize, usize, Id) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1, a2, a3)
}

#[inline(always)]
unsafe fn msg3_id_usize_usize_void(obj: Id, s: Sel, a0: Id, a1: usize, a2: usize) {
    let f: extern "C" fn(Id, Sel, Id, usize, usize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1, a2)
}

#[inline(always)]
unsafe fn msg3_ptr_usize_usize_void(obj: Id, s: Sel, a0: *const c_void, a1: usize, a2: usize) {
    let f: extern "C" fn(Id, Sel, *const c_void, usize, usize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1, a2)
}

#[inline(always)]
unsafe fn msg2_size_size_void(obj: Id, s: Sel, a0: MtlSize, a1: MtlSize) {
    let f: extern "C" fn(Id, Sel, MtlSize, MtlSize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1)
}

#[inline(always)]
unsafe fn msg3_id_usize_size_void(obj: Id, s: Sel, a0: Id, a1: usize, a2: MtlSize) {
    let f: extern "C" fn(Id, Sel, Id, usize, MtlSize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a0, a1, a2)
}

#[inline(always)]
unsafe fn msg5_copy_buf(
    obj: Id,
    s: Sel,
    src: Id,
    src_off: usize,
    dst: Id,
    dst_off: usize,
    size: usize,
) {
    let f: extern "C" fn(Id, Sel, Id, usize, Id, usize, usize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, src, src_off, dst, dst_off, size)
}

#[inline(always)]
unsafe fn msg3_fill_buf(obj: Id, s: Sel, buf: Id, loc: usize, len: usize, val: u8) {
    #[repr(C)]
    struct NsRange {
        location: usize,
        length: usize,
    }
    let f: extern "C" fn(Id, Sel, Id, NsRange, u8) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(
        obj,
        s,
        buf,
        NsRange {
            location: loc,
            length: len,
        },
        val,
    )
}

unsafe fn nsstring_to_rust(ns: Id) -> String {
    if ns.is_null() {
        return String::new();
    }
    let p = msg0_cstr(ns, sel(b"UTF8String\0"));
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

unsafe fn rust_to_nsstring(s: &str) -> Result<Id, String> {
    let cstr = CString::new(s).map_err(|_| "interior NUL in string".to_string())?;
    let cls = objc_getClass(b"NSString\0".as_ptr().cast());
    let ns = msg1_cstr_id(cls, sel(b"stringWithUTF8String:\0"), cstr.as_ptr());
    if ns.is_null() {
        Err("failed to allocate NSString".into())
    } else {
        Ok(ns)
    }
}

unsafe fn nserror_desc(err: Id) -> String {
    if err.is_null() {
        return "unknown Metal error".into();
    }
    let desc = msg0_id(err, sel(b"localizedDescription\0"));
    nsstring_to_rust(desc)
}

/// RAII Objective-C autorelease pool guard.
pub struct AutoreleasePool {
    token: *mut c_void,
}

impl AutoreleasePool {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            token: unsafe { objc_autoreleasePoolPush() },
        }
    }
}

impl Drop for AutoreleasePool {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.token) };
    }
}

/// Pre-cached Objective-C selectors for zero-overhead hot-loop Metal encoding.
#[derive(Clone, Copy)]
pub struct Selectors {
    pub cmd_buf_unretained: Sel,
    pub cmd_buf: Sel,
    pub compute_encoder: Sel,
    pub blit_encoder: Sel,
    pub set_pso: Sel,
    pub set_buf: Sel,
    pub set_buf_off: Sel,
    pub set_bytes: Sel,
    pub set_tg_mem: Sel,
    pub dispatch_tg: Sel,
    pub dispatch_tg_indirect: Sel,
    pub dispatch_threads: Sel,
    pub memory_barrier: Sel,
    pub copy_buf: Sel,
    pub fill_buf: Sel,
    pub end_encoding: Sel,
    pub commit: Sel,
    pub wait_completed: Sel,
    pub gpu_start_time: Sel,
    pub gpu_end_time: Sel,
}

impl Selectors {
    fn init() -> Self {
        Self {
            cmd_buf_unretained: sel(b"commandBufferWithUnretainedReferences\0"),
            cmd_buf: sel(b"commandBuffer\0"),
            compute_encoder: sel(b"computeCommandEncoder\0"),
            blit_encoder: sel(b"blitCommandEncoder\0"),
            set_pso: sel(b"setComputePipelineState:\0"),
            set_buf: sel(b"setBuffer:offset:atIndex:\0"),
            set_buf_off: sel(b"setBufferOffset:atIndex:\0"),
            set_bytes: sel(b"setBytes:length:atIndex:\0"),
            set_tg_mem: sel(b"setThreadgroupMemoryLength:atIndex:\0"),
            dispatch_tg: sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
            dispatch_tg_indirect: sel(
                b"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:\0",
            ),
            dispatch_threads: sel(b"dispatchThreads:threadsPerThreadgroup:\0"),
            memory_barrier: sel(b"memoryBarrierWithScope:\0"),
            copy_buf: sel(b"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:\0"),
            fill_buf: sel(b"fillBuffer:range:value:\0"),
            end_encoding: sel(b"endEncoding\0"),
            commit: sel(b"commit\0"),
            wait_completed: sel(b"waitUntilCompleted\0"),
            gpu_start_time: sel(b"GPUStartTime\0"),
            gpu_end_time: sel(b"GPUEndTime\0"),
        }
    }
}

pub struct MetalDevice {
    raw: NonNull<c_void>,
    pub sels: Selectors,
    pub name: String,
    pub max_buffer_len: usize,
    pub max_working_set: usize,
    pub max_tg_mem: usize,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    pub fn system_default() -> Result<Self, String> {
        let _pool = AutoreleasePool::new();
        let raw = unsafe { MTLCreateSystemDefaultDevice() };
        let Some(nn) = NonNull::new(raw) else {
            return Err("no Metal GPU device available".into());
        };
        let (name, max_buffer_len, max_working_set, max_tg_mem) = unsafe {
            let ns_name = msg0_id(raw, sel(b"name\0"));
            let name = nsstring_to_rust(ns_name);
            let max_buf = msg0_usize(raw, sel(b"maxBufferLength\0"));
            let max_ws = msg0_usize(raw, sel(b"recommendedMaxWorkingSetSize\0"));
            let max_tg = msg0_usize(raw, sel(b"maxThreadgroupMemoryLength\0"));
            (name, max_buf, max_ws, max_tg)
        };
        Ok(Self {
            raw: nn,
            sels: Selectors::init(),
            name,
            max_buffer_len,
            max_working_set,
            max_tg_mem,
        })
    }

    pub fn new_queue(&self) -> Result<MetalQueue, String> {
        let raw = unsafe { msg0_id(self.raw.as_ptr(), sel(b"newCommandQueue\0")) };
        NonNull::new(raw)
            .map(|nn| MetalQueue {
                raw: nn,
                sels: self.sels,
            })
            .ok_or_else(|| "failed to create MTLCommandQueue".into())
    }

    pub fn new_buffer_shared(&self, len: usize) -> Result<MetalBuffer, String> {
        self.new_buffer_with_options(len.max(16), MTL_RESOURCE_STORAGE_MODE_SHARED)
    }

    pub fn new_buffer_private(&self, len: usize) -> Result<MetalBuffer, String> {
        self.new_buffer_with_options(len.max(16), MTL_RESOURCE_STORAGE_MODE_PRIVATE)
    }

    pub fn new_buffer_with_options(&self, len: usize, options: usize) -> Result<MetalBuffer, String> {
        let raw = unsafe {
            msg2_usize_usize_id(
                self.raw.as_ptr(),
                sel(b"newBufferWithLength:options:\0"),
                len,
                options,
            )
        };
        let Some(nn) = NonNull::new(raw) else {
            return Err(format!("failed to allocate Metal buffer ({len} bytes)"));
        };
        let contents = if (options & MTL_RESOURCE_STORAGE_MODE_PRIVATE) == 0 {
            unsafe { msg0_id(raw, sel(b"contents\0")).cast::<u8>() }
        } else {
            std::ptr::null_mut()
        };
        Ok(MetalBuffer {
            raw: nn,
            len,
            contents,
        })
    }

    pub fn new_buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer, String> {
        let bytes = std::mem::size_of_val(data).max(16);
        let raw = unsafe {
            msg3_ptr_usize_usize_id(
                self.raw.as_ptr(),
                sel(b"newBufferWithBytes:length:options:\0"),
                data.as_ptr().cast(),
                bytes,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        let Some(nn) = NonNull::new(raw) else {
            return Err(format!("failed to create Metal buffer from slice ({bytes} bytes)"));
        };
        let contents = unsafe { msg0_id(raw, sel(b"contents\0")).cast::<u8>() };
        Ok(MetalBuffer {
            raw: nn,
            len: bytes,
            contents,
        })
    }

    /// Zero-copy wrap of a page-aligned `mmap` region as a shared `MTLBuffer`.
    /// Caller MUST guarantee the underlying mapping outlives the returned `MetalBuffer`.
    pub unsafe fn new_buffer_no_copy(&self, ptr: *const u8, len: usize) -> Result<MetalBuffer, String> {
        let page = 16384usize;
        if (ptr as usize) % page != 0 {
            return Err(format!("no-copy pointer {:p} not 16KB aligned", ptr));
        }
        let aligned_len = (len + page - 1) & !(page - 1);
        if aligned_len > self.max_buffer_len {
            return Err(format!(
                "file size {:.2} GB exceeds Metal maxBufferLength {:.2} GB",
                aligned_len as f64 / (1024.0 * 1024.0 * 1024.0),
                self.max_buffer_len as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        let raw = msg4_ptr_usize_usize_id_id(
            self.raw.as_ptr(),
            sel(b"newBufferWithBytesNoCopy:length:options:deallocator:\0"),
            ptr as *mut c_void,
            aligned_len,
            MTL_RESOURCE_STORAGE_MODE_SHARED,
            std::ptr::null_mut(),
        );
        let Some(nn) = NonNull::new(raw) else {
            return Err(format!(
                "newBufferWithBytesNoCopy failed for {:.2} GB",
                aligned_len as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        };
        Ok(MetalBuffer {
            raw: nn,
            len: aligned_len,
            contents: ptr as *mut u8,
        })
    }

    pub fn supports_metal4(&self) -> bool {
        // MTLGPUFamilyMetal4 = 5002, MTLGPUFamilyApple10 = 1010
        unsafe {
            msg1_long_bool(self.raw.as_ptr(), sel(b"supportsFamily:\0"), 5002)
                && msg1_long_bool(self.raw.as_ptr(), sel(b"supportsFamily:\0"), 1010)
        }
    }

    pub fn compile_library(&self, source: &str) -> Result<MetalLibrary, String> {
        self.compile_library_with_version(source, None)
    }

    pub fn compile_library_metal4(&self, source: &str) -> Result<MetalLibrary, String> {
        // MTLLanguageVersion4_0 = (4 << 16) | 0 = 0x40000
        self.compile_library_with_version(source, Some(0x40000))
    }

    fn compile_library_with_version(
        &self,
        source: &str,
        lang_version: Option<usize>,
    ) -> Result<MetalLibrary, String> {
        let _pool = AutoreleasePool::new();
        unsafe {
            let ns_src = rust_to_nsstring(source)?;
            let opts_cls = objc_getClass(b"MTLCompileOptions\0".as_ptr().cast());
            let opts = msg0_id(msg0_id(opts_cls, sel(b"alloc\0")), sel(b"init\0"));
            msg1_bool_void(opts, sel(b"setFastMathEnabled:\0"), true);
            if let Some(ver) = lang_version {
                msg1_usize_void(opts, sel(b"setLanguageVersion:\0"), ver);
            }
            let mut err: Id = std::ptr::null_mut();
            let lib = msg3_id_id_err_id(
                self.raw.as_ptr(),
                sel(b"newLibraryWithSource:options:error:\0"),
                ns_src,
                opts,
                &mut err,
            );
            objc_release(opts);
            let Some(nn) = NonNull::new(lib) else {
                return Err(format!("MSL compile error: {}", nserror_desc(err)));
            };
            Ok(MetalLibrary { raw: nn })
        }
    }

    pub fn new_pipeline(&self, lib: &MetalLibrary, fn_name: &str) -> Result<MetalPipeline, String> {
        let _pool = AutoreleasePool::new();
        unsafe {
            let ns_name = rust_to_nsstring(fn_name)?;
            let func = msg1_id_id(lib.raw.as_ptr(), sel(b"newFunctionWithName:\0"), ns_name);
            if func.is_null() {
                return Err(format!("Metal function '{fn_name}' not found in library"));
            }
            let mut err: Id = std::ptr::null_mut();
            let pso = msg2_id_err_id(
                self.raw.as_ptr(),
                sel(b"newComputePipelineStateWithFunction:error:\0"),
                func,
                &mut err,
            );
            objc_release(func);
            let Some(nn) = NonNull::new(pso) else {
                return Err(format!(
                    "pipeline creation failed for '{fn_name}': {}",
                    nserror_desc(err)
                ));
            };
            let max_threads = msg0_usize(pso, sel(b"maxTotalThreadsPerThreadgroup\0"));
            let simd_width = msg0_usize(pso, sel(b"threadExecutionWidth\0"));
            Ok(MetalPipeline {
                raw: nn,
                max_threads,
                simd_width,
            })
        }
    }

    /// Create an `MTLResidencySet` (macOS 15+ / Metal 4) pinning `bufs` for GPU residency.
    /// Returns `None` gracefully on older macOS versions that don't expose `MTLResidencySetDescriptor`.
    pub fn new_residency_set(&self, bufs: &[&MetalBuffer]) -> Option<MetalResidencySet> {
        let _pool = AutoreleasePool::new();
        unsafe {
            let desc_cls = objc_getClass(c"MTLResidencySetDescriptor".as_ptr());
            if desc_cls.is_null() {
                return None;
            }
            let desc = msg0_id(desc_cls, sel(b"new\0"));
            if desc.is_null() {
                return None;
            }
            msg1_usize_void(desc, sel(b"setInitialCapacity:\0"), bufs.len().max(1));
            let mut err: Id = std::ptr::null_mut();
            let rset = msg2_id_err_id(
                self.raw.as_ptr(),
                sel(b"newResidencySetWithDescriptor:error:\0"),
                desc,
                &mut err,
            );
            objc_release(desc);
            let nn = NonNull::new(rset)?;
            let add_sel = sel(b"addAllocation:\0");
            for b in bufs {
                msg1_id_void(rset, add_sel, b.as_raw());
            }
            msg0_void(rset, sel(b"commit\0"));
            msg0_void(rset, sel(b"requestResidency\0"));
            Some(MetalResidencySet { raw: nn })
        }
    }
}

pub struct MetalResidencySet {
    raw: NonNull<c_void>,
}

unsafe impl Send for MetalResidencySet {}
unsafe impl Sync for MetalResidencySet {}

impl MetalResidencySet {
    #[inline(always)]
    pub fn as_raw(&self) -> Id {
        self.raw.as_ptr()
    }
}

impl Drop for MetalResidencySet {
    fn drop(&mut self) {
        unsafe {
            msg0_void(self.raw.as_ptr(), sel(b"endResidency\0"));
            objc_release(self.raw.as_ptr());
        }
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw.as_ptr()) };
    }
}

pub struct MetalLibrary {
    raw: NonNull<c_void>,
}

unsafe impl Send for MetalLibrary {}
unsafe impl Sync for MetalLibrary {}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw.as_ptr()) };
    }
}

pub struct MetalPipeline {
    raw: NonNull<c_void>,
    pub max_threads: usize,
    pub simd_width: usize,
}

unsafe impl Send for MetalPipeline {}
unsafe impl Sync for MetalPipeline {}

impl MetalPipeline {
    #[inline(always)]
    pub fn as_raw(&self) -> Id {
        self.raw.as_ptr()
    }
}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw.as_ptr()) };
    }
}

pub struct MetalBuffer {
    raw: NonNull<c_void>,
    len: usize,
    contents: *mut u8,
}

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    #[inline(always)]
    pub fn as_raw(&self) -> Id {
        self.raw.as_ptr()
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.contents
    }

    #[inline(always)]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.contents
    }

    #[inline]
    pub unsafe fn as_slice<T>(&self, count: usize) -> &[T] {
        debug_assert!(!self.contents.is_null());
        debug_assert!(count * std::mem::size_of::<T>() <= self.len);
        std::slice::from_raw_parts(self.contents.cast::<T>(), count)
    }

    #[inline]
    pub unsafe fn as_mut_slice<T>(&self, count: usize) -> &mut [T] {
        debug_assert!(!self.contents.is_null());
        debug_assert!(count * std::mem::size_of::<T>() <= self.len);
        std::slice::from_raw_parts_mut(self.contents.cast::<T>(), count)
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw.as_ptr()) };
    }
}

pub struct MetalQueue {
    raw: NonNull<c_void>,
    pub sels: Selectors,
}

unsafe impl Send for MetalQueue {}
unsafe impl Sync for MetalQueue {}

impl MetalQueue {
    /// Attach an `MTLResidencySet` to this command queue (macOS 15+ / Metal 4).
    pub fn add_residency_set(&self, rset: &MetalResidencySet) {
        unsafe {
            let add_sel = sel(b"addResidencySet:\0");
            let resp_sel = sel(b"respondsToSelector:\0");
            let f: extern "C" fn(Id, Sel, Sel) -> bool =
                std::mem::transmute(objc_msgSend as *const c_void);
            if f(self.raw.as_ptr(), resp_sel, add_sel) {
                msg1_id_void(self.raw.as_ptr(), add_sel, rset.as_raw());
            }
        }
    }

    /// Allocate an autoreleased command buffer with unretained references (zero retain overhead).
    /// Must be called inside an `AutoreleasePool`.
    #[inline(always)]
    pub fn command_buffer<'a>(&self, _pool: &'a AutoreleasePool) -> MetalCmdBuf<'a> {
        let cb = unsafe { msg0_id(self.raw.as_ptr(), self.sels.cmd_buf_unretained) };
        debug_assert!(!cb.is_null());
        MetalCmdBuf {
            raw: cb,
            sels: self.sels,
            _life: PhantomData,
        }
    }
}

impl Drop for MetalQueue {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw.as_ptr()) };
    }
}

pub struct MetalCmdBuf<'a> {
    raw: Id,
    sels: Selectors,
    _life: PhantomData<&'a AutoreleasePool>,
}

impl<'a> MetalCmdBuf<'a> {
    #[inline(always)]
    pub fn compute_encoder(&self) -> MetalComputeEncoder<'a> {
        let enc = unsafe { msg0_id(self.raw, self.sels.compute_encoder) };
        debug_assert!(!enc.is_null());
        MetalComputeEncoder {
            bindings: [const { Cell::new((std::ptr::null_mut(), 0)) }; 8],
            raw: enc,
            sels: self.sels,
            _life: PhantomData,
        }
    }

    #[inline(always)]
    pub fn blit_encoder(&self) -> MetalBlitEncoder<'a> {
        let enc = unsafe { msg0_id(self.raw, self.sels.blit_encoder) };
        debug_assert!(!enc.is_null());
        MetalBlitEncoder {
            raw: enc,
            sels: self.sels,
            _life: PhantomData,
        }
    }

    #[inline(always)]
    pub fn commit(&self) {
        unsafe { msg0_void(self.raw, self.sels.commit) };
    }

    #[inline(always)]
    pub fn wait_until_completed(&self) {
        unsafe { msg0_void(self.raw, self.sels.wait_completed) };
    }

    #[inline(always)]
    pub fn gpu_duration_ms(&self) -> f64 {
        unsafe {
            let s = msg0_f64(self.raw, self.sels.gpu_start_time);
            let e = msg0_f64(self.raw, self.sels.gpu_end_time);
            (e - s) * 1e3
        }
    }

    /// Retain this command buffer so it can outlive the current `AutoreleasePool`
    /// (for async CPU/GPU pipelining).
    #[inline(always)]
    pub fn retain_owned(&self) -> OwnedMetalCmdBuf {
        unsafe { objc_retain(self.raw) };
        OwnedMetalCmdBuf {
            raw: self.raw,
            sels: self.sels,
        }
    }
}

pub struct OwnedMetalCmdBuf {
    raw: Id,
    sels: Selectors,
}

unsafe impl Send for OwnedMetalCmdBuf {}

impl OwnedMetalCmdBuf {
    #[inline(always)]
    pub fn wait_until_completed(&self) {
        unsafe { msg0_void(self.raw, self.sels.wait_completed) };
    }

    #[inline(always)]
    pub fn gpu_duration_ms(&self) -> f64 {
        unsafe {
            let s = msg0_f64(self.raw, self.sels.gpu_start_time);
            let e = msg0_f64(self.raw, self.sels.gpu_end_time);
            (e - s) * 1e3
        }
    }
}

impl Drop for OwnedMetalCmdBuf {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { objc_release(self.raw) };
    }
}

/// GPU-side stochastic & greedy sampling parameters (must match Metal shader struct byte-for-byte!).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuSampleParams {
    pub vocab_size: u32,
    pub n_blocks: u32,
    pub out_slot: u32,
    pub top_k: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: u32,
    pub rng_lo: u32,
    pub rng_hi: u32,
    pub _pad: u32,
}

impl GpuSampleParams {
    #[inline]
    pub fn is_pure_greedy(&self) -> bool {
        (self.temperature <= 1e-5 || self.top_k == 1)
            && (self.repeat_penalty <= 1.0 || self.repeat_last_n == 0)
    }

    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-5 || self.top_k == 1
    }
}

/// Handle to an in-flight asynchronous GPU forward pass + greedy/stochastic sampling.
pub struct PendingGreedy {
    pub cb: OwnedMetalCmdBuf,
    pub pos: usize,
    pub t_len: usize,
    pub out_slot: usize,
}

impl PendingGreedy {
    #[inline]
    pub fn out_slot(&self) -> usize {
        self.out_slot
    }
}

pub struct MetalComputeEncoder<'a> {
    // Buffer arguments persist across pipeline changes within an encoder.
    // Track hot slots only. A new encoder always starts with an empty cache.
    bindings: [Cell<(Id, usize)>; 8],
    raw: Id,
    sels: Selectors,
    _life: PhantomData<&'a AutoreleasePool>,
}

impl<'a> MetalComputeEncoder<'a> {
    #[inline(always)]
    pub fn set_pipeline(&self, pso: &MetalPipeline) {
        unsafe { msg1_id_void(self.raw, self.sels.set_pso, pso.as_raw()) };
    }

    #[inline(always)]
    pub fn set_buffer(&self, buf: &MetalBuffer, offset: usize, index: usize) {
        if let Some(slot) = self.bindings.get(index) {
            let next = (buf.as_raw(), offset);
            if slot.replace(next) == next {
                return;
            }
        }
        unsafe { msg3_id_usize_usize_void(self.raw, self.sels.set_buf, buf.as_raw(), offset, index) };
    }

    #[inline(always)]
    pub fn set_buffer_offset(&self, offset: usize, index: usize) {
        if let Some(slot) = self.bindings.get(index) {
            slot.set((std::ptr::null_mut(), 0));
        }
        unsafe { msg2_usize_usize_void(self.raw, self.sels.set_buf_off, offset, index) };
    }

    #[inline(always)]
    pub fn set_bytes<T: Copy>(&self, val: &T, index: usize) {
        if let Some(slot) = self.bindings.get(index) {
            slot.set((std::ptr::null_mut(), 0));
        }
        unsafe {
            msg3_ptr_usize_usize_void(
                self.raw,
                self.sels.set_bytes,
                (val as *const T).cast(),
                std::mem::size_of::<T>(),
                index,
            );
        }
    }

    #[inline(always)]
    pub fn set_tg_memory(&self, bytes: usize, index: usize) {
        unsafe { msg2_usize_usize_void(self.raw, self.sels.set_tg_mem, bytes, index) };
    }

    #[inline(always)]
    pub fn dispatch_threadgroups(&self, grid: MtlSize, tg: MtlSize) {
        unsafe { msg2_size_size_void(self.raw, self.sels.dispatch_tg, grid, tg) };
    }

    #[inline(always)]
    pub fn dispatch_threadgroups_indirect(
        &self,
        indirect_buf: &MetalBuffer,
        offset: usize,
        tg: MtlSize,
    ) {
        unsafe {
            msg3_id_usize_size_void(
                self.raw,
                self.sels.dispatch_tg_indirect,
                indirect_buf.as_raw(),
                offset,
                tg,
            )
        };
    }

    #[inline(always)]
    pub fn dispatch_threads(&self, threads: MtlSize, tg: MtlSize) {
        unsafe { msg2_size_size_void(self.raw, self.sels.dispatch_threads, threads, tg) };
    }

    #[inline(always)]
    pub fn memory_barrier_buffers(&self) {
        unsafe { msg1_usize_void(self.raw, self.sels.memory_barrier, 1) };
    }

    #[inline(always)]
    pub fn end(&self) {
        unsafe { msg0_void(self.raw, self.sels.end_encoding) };
    }
}

pub struct MetalBlitEncoder<'a> {
    raw: Id,
    sels: Selectors,
    _life: PhantomData<&'a AutoreleasePool>,
}

impl<'a> MetalBlitEncoder<'a> {
    #[inline(always)]
    pub fn copy_buffer(
        &self,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        size: usize,
    ) {
        unsafe {
            msg5_copy_buf(
                self.raw,
                self.sels.copy_buf,
                src.as_raw(),
                src_off,
                dst.as_raw(),
                dst_off,
                size,
            );
        }
    }

    #[inline(always)]
    pub fn fill_buffer(&self, buf: &MetalBuffer, offset: usize, len: usize, val: u8) {
        unsafe { msg3_fill_buf(self.raw, self.sels.fill_buf, buf.as_raw(), offset, len, val) };
    }

    #[inline(always)]
    pub fn end(&self) {
        unsafe { msg0_void(self.raw, self.sels.end_encoding) };
    }
}
