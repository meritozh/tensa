//! Single-encoder Metal command batch recorder (`clade:DES-398` Phase M0).
//!
//! Encodes an entire sequence of GPU dispatches into ONE `MTLCommandBuffer` + ONE
//! `MTLComputeCommandEncoder` without intermediate graph construction or memory-pool overhead.

use std::{fmt, ptr::NonNull};

use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDispatchType, MTLResource,
    MTLResourceUsage, MTLSize,
};
use tensa_core::{BackendError, CommandList, KernelEncoder, PendingWork, Result};

use crate::{
    buffer::BufferView,
    context::{ComputePipeline, MetalContext},
};

/// One in-flight `MTLCommandBuffer` paired with an open `MTLComputeCommandEncoder` (either serial
/// or `MTLDispatchType::Concurrent` with explicit buffer barriers, `clade:RFC-69`).
pub struct CommandBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    concurrent: bool,
    last_pipeline: Option<*const ProtocolObject<dyn MTLComputePipelineState>>,
    dispatch_count: usize,
    dispatches_since_barrier: usize,
    barrier_count: usize,
    label: Option<String>,
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBatch")
            .field("concurrent", &self.concurrent)
            .field("dispatch_count", &self.dispatch_count)
            .field("barrier_count", &self.barrier_count)
            .field("open", &self.encoder.is_some())
            .finish()
    }
}

impl CommandBatch {
    /// Creates a command buffer with explicit concurrency and unretained-reference controls
    /// (`clade:RFC-69`):
    /// - `concurrent`: opens `MTLDispatchType::Concurrent` so independent dispatches overlap on all
    ///   GPU cores; callers must invoke [`Self::barrier`] at true data-dependency boundaries.
    /// - `unretained`: uses `commandBufferWithUnretainedReferences` to skip ~1,800 ObjC ARC
    ///   retain/release pairs per batch (caller must keep all bound buffers alive until `wait()`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::CreationFailed`] if Metal fails to allocate the buffer or encoder.
    pub(crate) fn with_options(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        concurrent: bool,
        unretained: bool,
    ) -> Result<Self> {
        autoreleasepool(|_| {
            let cmd_buf = if unretained {
                queue.commandBufferWithUnretainedReferences()
            } else {
                queue.commandBuffer()
            }
            .ok_or_else(|| BackendError::CreationFailed("commandBuffer returned nil".to_owned()))?;
            let encoder = if concurrent {
                cmd_buf.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            } else {
                cmd_buf.computeCommandEncoder()
            }
            .ok_or_else(|| {
                BackendError::CreationFailed("computeCommandEncoder returned nil".to_owned())
            })?;
            Ok(Self {
                cmd_buf,
                encoder: Some(encoder),
                concurrent,
                last_pipeline: None,
                dispatch_count: 0,
                dispatches_since_barrier: 0,
                barrier_count: 0,
                label: None,
            })
        })
    }

    fn enc(&self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        self.encoder
            .as_deref()
            .ok_or_else(|| BackendError::Execution("compute encoder already ended".to_owned()))
    }

    /// Returns `true` if this batch uses `MTLDispatchType::Concurrent`.
    #[must_use]
    pub const fn is_concurrent(&self) -> bool {
        self.concurrent
    }
}

impl KernelEncoder<MetalContext> for CommandBatch {
    /// Sets the active compute pipeline state on the encoder, deduplicating consecutive bindings
    /// of the exact same pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if the encoder has already been finalized.
    fn set_kernel(&mut self, kernel: &ComputePipeline) -> Result<()> {
        let ptr: *const ProtocolObject<dyn MTLComputePipelineState> = kernel.raw();
        if self.last_pipeline == Some(ptr) {
            return Ok(());
        }
        self.enc()?.setComputePipelineState(kernel.raw());
        self.last_pipeline = Some(ptr);
        Ok(())
    }

    /// Binds a [`BufferView`] at shader argument index `index`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if the encoder has already been finalized.
    fn set_buffer(&mut self, index: usize, view: BufferView<'_>) -> Result<()> {
        let enc = self.enc()?;
        // SAFETY: `view.raw()` is a valid `MTLBuffer` and `view.offset()` is bounds-checked at
        // `BufferView` construction time.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBuffer_offset_atIndex(Some(view.raw()), view.offset(), index);
        }
        Ok(())
    }

    fn use_buffer_rw(&mut self, view: BufferView<'_>) -> Result<()> {
        let enc = self.enc()?;
        let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(view.raw());
        enc.useResource_usage(resource, MTLResourceUsage::Read | MTLResourceUsage::Write);
        Ok(())
    }

    /// Copies a small `Copy` uniform struct (`<= 4 KiB`) inline into the Metal command stream at
    /// `index`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `size_of::<T>() > 4096`.
    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = std::mem::size_of::<T>();
        if len > 4096 {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::set_bytes",
                reason: format!("inline constant struct {len}B exceeds 4096B Metal limit"),
            });
        }
        let enc = self.enc()?;
        let ptr = NonNull::from(value).cast::<std::ffi::c_void>();
        // SAFETY: `value` is a live `Copy` reference of `len` bytes; Metal copies the bytes inline
        // during `setBytes_length_atIndex`.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBytes_length_atIndex(ptr, len, index);
        }
        Ok(())
    }

    /// Dispatches a non-uniform thread grid `grid` with threadgroup dimensions `tg`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if the encoder has already been finalized.
    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        let enc = self.enc()?;
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: grid.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        self.dispatches_since_barrier = self.dispatches_since_barrier.saturating_add(1);
        Ok(())
    }

    /// Dispatches `tgs` threadgroups each containing `tg` threads.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if the encoder has already been finalized.
    fn dispatch_threadgroups(
        &mut self,
        tgs: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        let enc = self.enc()?;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: tgs.0,
                height: tgs.1,
                depth: tgs.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        self.dispatches_since_barrier = self.dispatches_since_barrier.saturating_add(1);
        Ok(())
    }
}

/// Handle to an already-committed asynchronous `MTLCommandBuffer`.
pub struct CommittedBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    label: Option<String>,
}

impl CommittedBatch {
    /// Returns the GPU execution interval in seconds once Metal has completed this batch.
    ///
    /// Metal reports zero timestamps until the command buffer has executed. Call [`Self::wait`]
    /// before reading this value. `None` is returned when the timestamps are unavailable or
    /// invalid, which keeps callers from treating a not-yet-started command buffer as a real
    /// zero-duration operation.
    #[must_use]
    pub fn gpu_elapsed_secs(&self) -> Option<f64> {
        let (start, end) = (self.cmd_buf.GPUStartTime(), self.cmd_buf.GPUEndTime());
        let elapsed = end - start;
        (start > 0.0 && end >= start && elapsed.is_finite() && elapsed > 0.0).then_some(elapsed)
    }
}

impl fmt::Debug for CommittedBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommittedBatch").finish()
    }
}

/// Ends a still-open encoder when a batch is dropped without being committed (an error path
/// between `begin` and commit), which Metal otherwise treats as a fatal API misuse. The
/// uncommitted command buffer is then released without executing.
impl Drop for CommandBatch {
    fn drop(&mut self) {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
    }
}

impl CommandList for CommandBatch {
    type Pending = CommittedBatch;

    /// Inserts an explicit GPU buffer memory barrier (`memoryBarrierWithScope(Buffers)`) when
    /// recording in concurrent dispatch mode (no-op for serial encoders).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if the encoder has already been finalized.
    fn barrier(&mut self) -> Result<()> {
        if self.concurrent && self.dispatches_since_barrier > 0 {
            let enc = self.enc()?;
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            self.barrier_count = self.barrier_count.saturating_add(1);
            self.dispatches_since_barrier = 0;
        }
        Ok(())
    }

    /// Number of compute dispatches recorded in this batch so far.
    fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    fn set_label(&mut self, label: &str) -> Result<()> {
        let label = label.trim();
        if label.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::set_label",
                reason: "command label must not be empty".to_owned(),
            });
        }
        let label_obj = NSString::from_str(label);
        self.cmd_buf.setLabel(Some(&label_obj));
        self.label = Some(label.to_owned());
        Ok(())
    }

    /// Finalizes the compute encoder, commits the command buffer asynchronously, and returns a
    /// completion handle so callers can overlap the next step's CPU work.
    fn commit_async(mut self) -> CommittedBatch {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
        self.cmd_buf.commit();
        CommittedBatch {
            cmd_buf: self.cmd_buf.clone(),
            label: self.label.clone(),
        }
    }

    /// Finalizes, commits, and synchronously waits for GPU completion, surfacing any Metal error.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if the command buffer finishes in `Error` status.
    fn commit_and_wait(self) -> Result<()> {
        self.commit_async().wait()
    }
}

impl PendingWork for CommittedBatch {
    /// Blocks until the GPU completes execution and checks for Metal runtime errors.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if GPU execution failed.
    fn wait(self) -> Result<()> {
        autoreleasepool(|_| {
            self.cmd_buf.waitUntilCompleted();
            if std::env::var_os("TENSA_GPU_TIMING").is_some()
                && let Some(seconds) = self.gpu_elapsed_secs()
            {
                tracing::info!(
                    stage = self.label.as_deref().unwrap_or("unlabeled"),
                    gpu_ms = seconds * 1_000.0,
                    "metal command buffer completed"
                );
            }
            if self.cmd_buf.status() == MTLCommandBufferStatus::Error {
                let reason = self.cmd_buf.error().map_or_else(
                    || "unknown GPU error".to_owned(),
                    |e| e.localizedDescription().to_string(),
                );
                return Err(BackendError::Execution(reason));
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Placement};

    use crate::MetalContext;

    #[test]
    fn test_should_saturate_command_batch_counters_at_usize_max() -> Result<()> {
        let ctx = MetalContext::new()?;
        let lib = ctx.compile_source(
            "test_noop",
            "kernel void noop_copy(device const uint* src [[buffer(0)]], device uint* dst \
             [[buffer(1)]], constant uint* params [[buffer(2)]], uint gid \
             [[thread_position_in_grid]]) { if (gid == 0) { dst[0] = src[0] + params[0]; } }",
        )?;
        let pipe = lib.kernel("noop_copy")?;
        let src = ctx.alloc_buffer(64, Placement::Host)?;
        let dst = ctx.alloc_buffer(64, Placement::Host)?;

        let mut batch = ctx.begin_concurrent_batch(true)?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, src.view())?;
        batch.set_buffer(1, dst.view())?;
        let params: [u32; 3] = [0, 0, 1];
        batch.set_bytes(2, &params)?;

        batch.dispatch_count = usize::MAX;
        batch.dispatches_since_barrier = usize::MAX;
        batch.barrier_count = usize::MAX;

        batch.dispatch_threads((1, 1, 1), (1, 1, 1))?;
        assert_eq!(batch.dispatch_count(), usize::MAX);
        assert_eq!(batch.dispatches_since_barrier, usize::MAX);

        batch.barrier()?;
        assert_eq!(batch.barrier_count, usize::MAX);
        assert_eq!(batch.dispatches_since_barrier, 0);

        batch.dispatch_count = usize::MAX;
        batch.dispatches_since_barrier = usize::MAX;
        batch.dispatch_threadgroups((1, 1, 1), (1, 1, 1))?;
        assert_eq!(batch.dispatch_count(), usize::MAX);
        assert_eq!(batch.dispatches_since_barrier, usize::MAX);

        batch.commit_and_wait()?;
        Ok(())
    }
}
