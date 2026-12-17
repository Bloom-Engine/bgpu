//! Live GPU memory by kind, for a game's diagnostics (`getDeviceMetric` 20 to 28,
//! `app_services::device_info`). Counted by Bloom's Metal as objects are made and
//! freed: the bytes Metal gives for each (`allocatedSize`, or a buffer's length), so
//! what is freed leaves the count when the object is, after the GPU is done with it.
//! Elsewhere nothing counts, and `counted()` is false.
//!
//! A program asks its device: `Device::memory_report()` gives the live bytes of each kind, and
//! says which kinds the backend does not count (`MemoryReport::not_counted`), so that "no bytes"
//! and "not counted" are never the same answer.
#![cfg_attr(not(bloom_metal), allow(dead_code))]

use crate::gpu::{BufferUsages, TextureUsages};
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

/// What a piece of GPU memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Kind {
    /// A texture that no pass draws into: pictures, and what compute passes write.
    Texture,
    /// A buffer is counted once, by the first of its usages in this order.
    VertexBuffer,
    IndexBuffer,
    UniformBuffer,
    /// Storage, indirect, copy and query buffers.
    OtherBuffer,
    /// The memory writes go through to the GPU (`Queue::write_buffer` and the like).
    Staging,
    /// A mesh's acceleration structure.
    Blas,
    /// A scene's acceleration structure.
    Tlas,
    /// A texture with `RENDER_ATTACHMENT` usage, the surface's while the program holds one.
    RenderTarget,
}

const KINDS: usize = 9;

impl Kind {
    /// Every kind, in the order they are declared.
    pub const ALL: [Kind; KINDS] = [
        Kind::Texture,
        Kind::VertexBuffer,
        Kind::IndexBuffer,
        Kind::UniformBuffer,
        Kind::OtherBuffer,
        Kind::Staging,
        Kind::Blas,
        Kind::Tlas,
        Kind::RenderTarget,
    ];
}

/// What `Device::memory_report` gives: the live bytes of each kind this backend counts, and what
/// the device says it has allocated in all. The counts are the process's: every device of the
/// process adds to them, so two devices give the same report.
///
/// Bloom's Metal counts every kind. Vulkan, Direct3D 12 and the browser's WebGPU count none, so
/// far: there every kind is in `not_counted`, and `total` is `None`. A backend of your own that
/// counts nothing answers `MemoryReport::default()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    live: [Option<u64>; KINDS],
    /// All the memory the device has allocated for this process, where the system says
    /// (`device_allocated`): the kinds, and what they do not count. `None` where it does not.
    pub device_allocated: Option<u64>,
}

impl MemoryReport {
    /// A report with these bytes for these kinds, and every other kind not counted: for a
    /// backend that counts its own memory.
    pub fn of(counted: &[(Kind, u64)], device_allocated: Option<u64>) -> Self {
        let mut live = [None; KINDS];
        for (kind, bytes) in counted {
            live[*kind as usize] = Some(*bytes);
        }
        Self {
            live,
            device_allocated,
        }
    }

    /// Live bytes of `kind`, or `None` when this backend does not count it.
    pub fn live(&self, kind: Kind) -> Option<u64> {
        self.live[kind as usize]
    }

    /// The kinds this backend does not count.
    pub fn not_counted(&self) -> Vec<Kind> {
        Kind::ALL
            .into_iter()
            .filter(|kind| self.live(*kind).is_none())
            .collect()
    }

    /// The live bytes of the kinds that are counted, together; `None` when none is.
    pub fn total(&self) -> Option<u64> {
        let counted: Vec<u64> = self.live.iter().flatten().copied().collect();
        (!counted.is_empty()).then(|| counted.iter().sum())
    }
}

/// The report of this build's backend, now. `Device::memory_report` on Bloom's backends.
pub fn report() -> MemoryReport {
    if !counted() {
        return MemoryReport::default();
    }
    let mut live = [None; KINDS];
    for kind in Kind::ALL {
        live[kind as usize] = Some(self::live(kind).max(0) as u64);
    }
    MemoryReport {
        live,
        device_allocated: device_allocated(),
    }
}
static LIVE: [AtomicI64; KINDS] = [const { AtomicI64::new(0) }; KINDS];

/// Whether this build's backend counts (Bloom's Metal).
pub const fn counted() -> bool {
    cfg!(bloom_metal)
}

/// Live bytes of `kind`.
pub fn live(kind: Kind) -> i64 {
    LIVE[kind as usize].load(Relaxed)
}

/// All the memory the Metal device has allocated for this process (`currentAllocatedSize`):
/// the kinds above, and what they do not count (drawables, pipelines, the driver's own). Bloom's
/// Metal takes the system's default device, which this asks too. `None` on other backends.
pub fn device_allocated() -> Option<u64> {
    #[cfg(bloom_metal)]
    {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
        MTLCreateSystemDefaultDevice().map(|device| device.currentAllocatedSize() as u64)
    }
    #[cfg(not(bloom_metal))]
    {
        None
    }
}

/// The device's and the process's memory, as the system reports it (Bloom's Metal; issue 375):
/// what the GPU has allocated against the working set the device recommends, and the process's
/// footprint against the system's memory pressure, to tell work that costs more because memory is
/// short from work that grew.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// `currentAllocatedSize`, bytes.
    pub allocated: u64,
    /// `recommendedMaxWorkingSetSize`, bytes: past it, Metal says, performance may suffer.
    pub recommended: u64,
    /// `hasUnifiedMemory`.
    pub unified: bool,
    /// The process's physical footprint (`task_info`, `TASK_VM_INFO`, `phys_footprint`), bytes.
    pub footprint: Option<u64>,
    /// The highest memory pressure seen since the last `state()`: 1 normal, 2 warning, 4 critical
    /// (`kern.memorystatus_vm_pressure_level`), 0 when the system does not say.
    pub pressure: u32,
    /// The worst thermal state seen since the last `state()`, `NSProcessInfo.thermalState` + 1:
    /// 1 nominal, 2 fair, 3 serious, 4 critical; 0 when not looked at. A step in frame time that
    /// stays is as often the clock coming down as memory.
    pub thermal: u32,
}

static PRESSURE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static THERMAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Looks at the system's memory pressure: called once a frame, so a printed window holds the
/// highest level of any of its frames. A sysctl read; nothing on other backends.
pub fn sample_pressure() {
    #[cfg(bloom_metal)]
    {
        let mut level: libc::c_int = 0;
        let mut size = std::mem::size_of::<libc::c_int>();
        let name = c"kern.memorystatus_vm_pressure_level";
        // SAFETY: a valid name and an int-sized buffer with its size.
        let ok = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut level as *mut libc::c_int).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        } == 0;
        if ok {
            PRESSURE.fetch_max(level.max(0) as u32, Relaxed);
        }
        let thermal = objc2_foundation::NSProcessInfo::processInfo().thermalState();
        THERMAL.fetch_max(thermal.0.max(0) as u32 + 1, Relaxed);
    }
}

/// The process's footprint from Mach's `task_info`, which the public headers of macOS, iOS, tvOS and
/// visionOS all declare (`mach/task.h`, `mach/task_info.h`). `proc_pid_rusage` gives the same number,
/// but only macOS's headers declare it, and from 0.2.190 the libc crate does so for macOS alone.
/// Declared here rather than taken from libc, which has no `TASK_VM_INFO` and calls its
/// `mach_task_self` deprecated.
#[cfg(bloom_metal)]
mod mach {
    /// `TASK_VM_INFO`.
    const TASK_VM_INFO: u32 = 22;
    /// `TASK_VM_INFO_REV1_COUNT`: the record up to `phys_footprint`, in `natural_t`s. The kernel
    /// fills as much of the record as it is asked for, so the later revisions are left out.
    const REV1_COUNT: u32 = 38;

    /// `struct task_vm_info` up to its first revision.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct TaskVmInfo {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        /// `resident_size` to `compressed_lifetime`: sixteen sizes not read here.
        sizes: [u64; 16],
        phys_footprint: u64,
    }

    const _: () = assert!(std::mem::size_of::<TaskVmInfo>() == REV1_COUNT as usize * 4);
    const _: () = assert!(std::mem::offset_of!(TaskVmInfo, phys_footprint) == 144);

    extern "C" {
        /// This task's port: what the C macro `mach_task_self()` reads.
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> i32;
    }

    /// `phys_footprint`, bytes; `None` when the system does not give it.
    pub fn footprint() -> Option<u64> {
        let mut info = TaskVmInfo::default();
        let mut count = REV1_COUNT;
        // SAFETY: this task's own port, set before the program starts, and a record of `count`
        // `natural_t`s, which the kernel writes no further than.
        let result = unsafe {
            task_info(
                mach_task_self_,
                TASK_VM_INFO,
                (&mut info as *mut TaskVmInfo).cast(),
                &mut count,
            )
        };
        // 0 is KERN_SUCCESS; a smaller count back means the record ends before the footprint.
        (result == 0 && count >= REV1_COUNT).then_some(info.phys_footprint)
    }
}

/// The memory state now, and the pressure since the last call. `None` on other backends.
pub fn state() -> Option<State> {
    #[cfg(bloom_metal)]
    {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
        let device = MTLCreateSystemDefaultDevice()?;
        Some(State {
            allocated: device.currentAllocatedSize() as u64,
            recommended: device.recommendedMaxWorkingSetSize(),
            unified: device.hasUnifiedMemory(),
            footprint: mach::footprint(),
            pressure: PRESSURE.swap(0, Relaxed),
            thermal: THERMAL.swap(0, Relaxed),
        })
    }
    #[cfg(not(bloom_metal))]
    {
        None
    }
}

pub(crate) fn add(kind: Kind, bytes: i64) {
    LIVE[kind as usize].fetch_add(bytes, Relaxed);
}

/// The kind a buffer of `usage` is counted as.
pub(crate) fn buffer_kind(usage: BufferUsages) -> Kind {
    if usage.contains(BufferUsages::VERTEX) {
        Kind::VertexBuffer
    } else if usage.contains(BufferUsages::INDEX) {
        Kind::IndexBuffer
    } else if usage.contains(BufferUsages::UNIFORM) {
        Kind::UniformBuffer
    } else {
        Kind::OtherBuffer
    }
}

/// The kind a texture of `usage` is counted as.
pub(crate) fn texture_kind(usage: TextureUsages) -> Kind {
    if usage.contains(TextureUsages::RENDER_ATTACHMENT) {
        Kind::RenderTarget
    } else {
        Kind::Texture
    }
}

/// `bytes` of `kind` until it is dropped: kept with the object it counts.
#[derive(Debug)]
pub(crate) struct Held {
    kind: Kind,
    bytes: i64,
}

impl Held {
    pub fn new(kind: Kind, bytes: usize) -> Self {
        let bytes = bytes as i64;
        add(kind, bytes);
        Self { kind, bytes }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        add(self.kind, -self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_bytes_leave_when_dropped() {
        // Staging is touched by no other test of this module; other tests may make
        // objects of the other kinds on a GPU at the same time.
        let before = live(Kind::Staging);
        let held = Held::new(Kind::Staging, 4096);
        assert_eq!(live(Kind::Staging), before + 4096);
        drop(held);
        assert_eq!(live(Kind::Staging), before);
    }

    #[test]
    fn a_report_says_what_is_not_counted() {
        let none = MemoryReport::default();
        assert_eq!(none.not_counted(), Kind::ALL.to_vec());
        assert_eq!(none.total(), None);
        assert_eq!(none.live(Kind::Texture), None);

        let some = MemoryReport::of(&[(Kind::Texture, 100), (Kind::Staging, 0)], Some(4096));
        assert_eq!(some.live(Kind::Texture), Some(100));
        // Counted and empty is not "not counted".
        assert_eq!(some.live(Kind::Staging), Some(0));
        assert_eq!(some.total(), Some(100));
        assert_eq!(some.not_counted().len(), KINDS - 2);
        assert!(!some.not_counted().contains(&Kind::Staging));
        assert_eq!(some.device_allocated, Some(4096));
    }

    /// The device's own answer, on whichever backend the build has: a backend that counts shows
    /// a live buffer's bytes under its kind, and one that does not says so for every kind.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_device_reports_its_memory_or_says_it_does_not_count() {
        let Some((device, _queue)) = crate::gpu::resolve_tests::device() else {
            return;
        };
        const SIZE: u64 = 1 << 20;
        let buffer = device.create_buffer(&crate::gpu::BufferDescriptor {
            label: Some("memory report"),
            size: SIZE,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let report = device.memory_report();
        if counted() {
            assert!(report.not_counted().is_empty(), "{report:?}");
            // Other tests make and free objects at the same time, so the count is a floor.
            let uniform = report.live(Kind::UniformBuffer).expect("counted");
            assert!(
                uniform >= SIZE,
                "a live {SIZE}-byte uniform buffer, and {report:?}"
            );
            assert!(report.total().expect("counted") >= SIZE);
            assert!(report.device_allocated.is_some());
            eprintln!("memory report: {report:?}");
        } else {
            assert_eq!(report, MemoryReport::default());
            assert_eq!(report.not_counted(), Kind::ALL.to_vec());
            assert_eq!(report.total(), None);
            eprintln!("memory report: this backend counts no kind");
        }
        drop(buffer);
    }

    /// The footprint is the number `proc_pid_rusage` gives, which it was read from before. Other
    /// tests allocate at the same time, so the two are compared in a moment when it stands still:
    /// one reading between two equal ones of the other call.
    #[cfg(all(bloom_metal, target_os = "macos"))]
    #[test]
    fn the_footprint_is_the_one_proc_pid_rusage_gives() {
        fn rusage() -> u64 {
            // SAFETY: a zeroed v2 record, the flavour asked for, of this process.
            unsafe {
                let mut info: libc::rusage_info_v2 = std::mem::zeroed();
                let out = (&mut info as *mut libc::rusage_info_v2).cast();
                let result = libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, out);
                assert_eq!(result, 0, "proc_pid_rusage");
                info.ri_phys_footprint
            }
        }
        let mut last = (0, 0, 0);
        for _ in 0..10_000 {
            let before = rusage();
            let ours = mach::footprint().expect("task_info gives a footprint");
            last = (before, ours, rusage());
            if last.0 == last.1 && last.1 == last.2 {
                assert!(ours > 0);
                eprintln!("memory footprint: {ours} bytes from both calls");
                return;
            }
        }
        panic!("the two calls never agreed; the last readings: {last:?}");
    }

    #[test]
    fn a_buffer_is_counted_by_its_first_usage() {
        let both = BufferUsages::VERTEX | BufferUsages::INDEX;
        assert_eq!(buffer_kind(both), Kind::VertexBuffer);
        assert_eq!(
            buffer_kind(BufferUsages::INDEX | BufferUsages::COPY_DST),
            Kind::IndexBuffer
        );
        assert_eq!(buffer_kind(BufferUsages::UNIFORM), Kind::UniformBuffer);
        assert_eq!(buffer_kind(BufferUsages::STORAGE), Kind::OtherBuffer);
    }

    #[test]
    fn a_texture_that_is_drawn_into_is_a_render_target() {
        let sampled = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
        assert_eq!(texture_kind(sampled), Kind::Texture);
        assert_eq!(
            texture_kind(sampled | TextureUsages::STORAGE_BINDING),
            Kind::Texture
        );
        assert_eq!(
            texture_kind(sampled | TextureUsages::RENDER_ATTACHMENT),
            Kind::RenderTarget
        );
    }

    #[test]
    fn every_kind_is_at_its_own_number() {
        for (at, kind) in Kind::ALL.into_iter().enumerate() {
            assert_eq!(kind as usize, at);
        }
    }
}
