//! Buffers and textures destroyed before their last handle drops (`destroy`, WebGPU's).
//!
//! With `Validation::Full` a destroyed object's memory is freed early, through the device's list of
//! dropped objects, so after the work submitted so far and while no encoder is open, as a drop is.
//! That keeps it for the command buffers recorded before. A command recorded after that names it
//! is a recording error, so its command buffer is invalid (`DeviceErrors::uses`); and a command
//! buffer recorded before, submitted after, is refused at the submit, as WebGPU refuses one that
//! uses a destroyed object (`Uses`). So no command that names freed memory reaches the GPU.
//!
//! Without it, `destroy` frees nothing early: it marks the object, and mapping it is an error. The
//! memory goes with the last handle, as before, and the renderer pays nothing.
//!
//! A buffer's last use is here too, for `map_async`, which waits for the last submission that
//! used the buffer and no longer for all of them. Only for a buffer that can be mapped and can
//! otherwise only be copied from or to (`Life::of_buffer`): the commands that name such a buffer
//! are few, all the encoder's own, and each notes it (`Uses::note`). The submit stamps what its
//! command buffers noted (`Uses::submitted`), and `Queue::write_buffer` stamps the submission to
//! come. Any other buffer that can be mapped waits for all the work submitted, as before: a pass
//! names its buffers too often to note each.

use crate::gpu::BufferUsages;
use std::sync::atomic::{
    AtomicU64, AtomicU8, Ordering::AcqRel, Ordering::Acquire, Ordering::Release,
};
use std::sync::Arc;

/// Whether a buffer or texture is destroyed, or invalid from the start (`feature_check.rs`),
/// shared by its handles. Either way it may not be used. And a buffer's last use.
#[derive(Clone, Debug, Default)]
pub(crate) struct Life(Arc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    state: AtomicU8,
    /// Its last use is kept (`Life::of_buffer`).
    tracked: bool,
    /// The number of the last submission that used it, of those that count from 1. 0: none.
    last_use: AtomicU64,
}

const ALIVE: u8 = 0;
const DESTROYED: u8 = 1;
const INVALID: u8 = 2;

impl Life {
    /// Marks it destroyed: true the first time, and not for an invalid object, whose memory goes
    /// with its last handle.
    pub fn destroy(&self) -> bool {
        let state = &self.0.state;
        let swapped = state.compare_exchange(ALIVE, DESTROYED, AcqRel, Acquire);
        swapped.is_ok()
    }

    /// Made invalid: a validation error when made, and every use after.
    #[cfg_attr(bloom_d3d12, allow(dead_code))]
    pub fn invalidate(&self) {
        self.0.state.store(INVALID, Release);
    }

    /// Invalid from the start: its creation was refused, and it may stand in with another format
    /// or size (`feature_check::instead`), so no command may name it, with or without `Full`.
    pub fn invalid(&self) -> bool {
        self.0.state.load(Acquire) == INVALID
    }

    /// Destroyed or invalid: it may not be used.
    pub fn destroyed(&self) -> bool {
        self.0.state.load(Acquire) != ALIVE
    }

    /// Why it may not be used, for messages: "<what> is destroyed".
    pub fn why(&self) -> &'static str {
        match self.0.state.load(Acquire) {
            INVALID => "is invalid (its creation was refused)",
            _ => "is destroyed",
        }
    }

    /// Of a buffer with `usage`. Its last use is kept if it can be mapped and has no usage but
    /// mapping and copying: then only the encoder's copies, `clear_buffer` and
    /// `Queue::write_buffer` use it on the GPU.
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    pub fn of_buffer(usage: BufferUsages) -> Self {
        let mapped = BufferUsages::MAP_READ | BufferUsages::MAP_WRITE;
        let copied = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        Self(Arc::new(Inner {
            tracked: usage.intersects(mapped) && (mapped | copied).contains(usage),
            ..Default::default()
        }))
    }

    /// Whether its last use is kept. If not, a map of it waits for all the work submitted.
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    pub fn tracked(&self) -> bool {
        self.0.tracked
    }

    /// The number of the last submission that used it; 0 if none did. Of a tracked buffer. Read
    /// and written under the queue's lock, which orders it with the submits.
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    pub fn last_use(&self) -> u64 {
        self.0.last_use.load(Acquire)
    }

    /// Submission `index` uses it.
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    pub fn used(&self, index: u64) {
        if self.0.tracked {
            self.0.last_use.fetch_max(index, AcqRel);
        }
    }
}

/// The buffers and textures a command buffer names, kept with `Validation::Full` only: one
/// destroyed by the time it is submitted makes it refused.
///
/// And, always, the buffers among them whose last use is kept (`Life::tracked`), which the submit
/// stamps.
#[derive(Debug, Default)]
pub(crate) struct Uses(Vec<Life>, Vec<Life>);

impl Uses {
    pub fn add(&mut self, life: &Life) {
        // The same object named again and again (a vertex buffer per draw) is kept once in a row.
        if !self
            .0
            .last()
            .is_some_and(|last| Arc::ptr_eq(&last.0, &life.0))
        {
            self.0.push(life.clone());
        }
    }

    pub fn destroyed(&self) -> bool {
        self.0.iter().any(Life::destroyed)
    }

    /// A command of the encoder names `life`: kept if its last use is. Every command that can
    /// name such a buffer calls this (the copies, `clear_buffer`, `resolve_query_set`).
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    #[inline]
    pub fn note(&mut self, life: &Life) {
        if life.tracked()
            && !self
                .1
                .last()
                .is_some_and(|last| Arc::ptr_eq(&last.0, &life.0))
        {
            self.1.push(life.clone());
        }
    }

    /// Its commands go out in submission `index`. Under the queue's lock.
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    pub fn submitted(&self, index: u64) {
        for life in &self.1 {
            life.used(index);
        }
    }
}

/// The lives of the buffers and textures `desc` names, for its bind group (`Validation::Full`).
/// Also under an external backend: the base it is built over calls it.
#[cfg(not(bloom_webgpu))]
pub(crate) fn lives(desc: &crate::gpu::BindGroupDescriptor<'_>) -> Box<[Life]> {
    use crate::gpu::BindingResource as R;
    let mut lives = Vec::new();
    for entry in desc.entries {
        match &entry.resource {
            R::Buffer(binding) => lives.push(binding.buffer.life().clone()),
            R::TextureView(view) => lives.push(view.texture().life().clone()),
            R::TextureViewArray(views) => {
                lives.extend(views.iter().map(|view| view.texture().life().clone()))
            }
            _ => {}
        }
    }
    lives.into()
}
