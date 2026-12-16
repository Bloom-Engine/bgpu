//! GPU time by pass: a recorder over timestamp queries, for any backend that has them.
//!
//! A program labels the passes it wants timed, resolves once a frame, and gets a report of each
//! frame: when each pass began and ended on the GPU. It is built on bgpu's own calls (a
//! timestamp query set, `resolve_query_set`, a buffer copy, `map_async`), so every backend with
//! `Features::TIMESTAMP_QUERY` has it and no backend carries code for it.
//!
//! ```ignore
//! let mut timings = PassTimings::new(&device, &queue, 32)?;       // None without the feature
//! // each frame:
//! let pass = encoder.begin_render(&RenderTargets { timestamps: timings.render_pass("sky"), .. });
//! drop(pass);
//! timings.resolve(&mut encoder);                                  // after the last pass
//! queue.submit([encoder.finish()]);
//! timings.end_frame(&device);                                     // never waits
//! for report in timings.take_reports() { .. }                     // a frame or more late
//! ```
//!
//! A frame's timestamps come back when the GPU has done the frame, so `take_reports` gives
//! frames a frame or more old. `wait_report` (not in a browser) waits for this frame's instead:
//! it stops the CPU until the GPU is done, which changes what is measured.
//!
//! Each frame in flight has its own query set and buffers (a ring of `DEFAULT_SLOTS`): a frame
//! still being resolved is never written by the next. A frame that finds every slot busy is not
//! timed, and `frames_not_kept` counts it.

use super::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoder, ComputePassTimestampWrites, Device,
    Features, MapMode, PollType, QuerySet, QuerySetDescriptor, QueryType, Queue,
    RenderPassTimestampWrites,
};
use std::borrow::Cow;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// How many frames can be on their way back at once, unless `with_slots` says otherwise.
pub const DEFAULT_SLOTS: usize = 3;

const FREE: u8 = 0;
/// Its map is asked for and has not answered.
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;
const FAILED: u8 = 3;

/// One pass of a frame: when it began and ended on the GPU, in nanoseconds since the earliest
/// pass of its frame began.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassTime {
    pub label: Cow<'static, str>,
    pub begin_ns: u64,
    pub end_ns: u64,
}

/// One frame's passes, in the order they were labelled. Passes that share a label stay
/// separate entries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameReport {
    /// Counted from 0 by `end_frame` and `wait_report`.
    pub frame: u64,
    pub passes: Vec<PassTime>,
    /// Passes that asked for timing after the frame's `max_passes` were given out.
    pub dropped: u32,
    /// Passes left out because a timestamp was not written or their end was not after their
    /// beginning: a pass that draws nothing on some drivers (Metal writes no end for a pass that
    /// only clears), or a pass that was labelled and never submitted.
    pub skipped: u32,
}

impl FrameReport {
    /// How long the GPU was in any of the passes: their spans together, an overlap counted once.
    pub fn busy_ns(&self) -> u64 {
        let spans: Vec<(u64, u64)> = self
            .passes
            .iter()
            .map(|pass| (pass.begin_ns, pass.end_ns))
            .collect();
        union_ns(&spans)
    }
}

/// The length of the union of `spans` (begin, end): overlaps counted once.
pub fn union_ns(spans: &[(u64, u64)]) -> u64 {
    let mut sorted: Vec<(u64, u64)> = spans.iter().copied().filter(|(b, e)| e > b).collect();
    sorted.sort_unstable();
    let mut total = 0;
    let mut open: Option<(u64, u64)> = None;
    for (begin, end) in sorted {
        open = match open {
            Some((from, to)) if begin <= to => Some((from, to.max(end))),
            Some((from, to)) => {
                total += to - from;
                Some((begin, end))
            }
            None => Some((begin, end)),
        };
    }
    total + open.map_or(0, |(from, to)| to - from)
}

/// One frame's queries and their way back.
struct Slot {
    queries: QuerySet,
    resolve: Buffer,
    readback: Buffer,
    state: Arc<AtomicU8>,
    /// The labels of this frame, with the indices of their two queries.
    pending: Vec<(Cow<'static, str>, u32, u32)>,
    /// Queries given out this frame.
    next: u32,
    dropped: u32,
    /// `resolve` has recorded this frame's resolve and copy.
    resolved: bool,
    frame: u64,
}

/// The recorder. See the module's text.
pub struct PassTimings {
    slots: Vec<Slot>,
    max_passes: u32,
    period_ns: f64,
    /// The slot of the frame being recorded, once a pass has asked.
    current: Option<usize>,
    /// This frame found no free slot: its passes are not timed.
    full: bool,
    frame: u64,
    ready: Vec<FrameReport>,
    not_kept: u64,
    failed: u64,
}

impl PassTimings {
    /// A recorder for up to `max_passes` timed passes a frame. `None` when the device was made
    /// without `Features::TIMESTAMP_QUERY`.
    pub fn new(device: &Device, queue: &Queue, max_passes: u32) -> Option<Self> {
        Self::with_slots(device, queue, max_passes, DEFAULT_SLOTS)
    }

    /// As `new`, with `slots` frames on their way back at once (at least one).
    pub fn with_slots(
        device: &Device,
        queue: &Queue,
        max_passes: u32,
        slots: usize,
    ) -> Option<Self> {
        if !device.features().contains(Features::TIMESTAMP_QUERY) || max_passes == 0 {
            return None;
        }
        let bytes = u64::from(max_passes) * 2 * 8;
        let slots = (0..slots.max(1))
            .map(|_| Slot {
                queries: device.create_query_set(&QuerySetDescriptor {
                    label: Some("bgpu pass timings"),
                    ty: QueryType::Timestamp,
                    count: max_passes * 2,
                }),
                resolve: device.create_buffer(&BufferDescriptor {
                    label: Some("bgpu pass timings: resolve"),
                    size: bytes,
                    usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&BufferDescriptor {
                    label: Some("bgpu pass timings: readback"),
                    size: bytes,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(FREE)),
                pending: Vec::new(),
                next: 0,
                dropped: 0,
                resolved: false,
                frame: 0,
            })
            .collect();
        Some(Self {
            slots,
            max_passes,
            period_ns: f64::from(queue.get_timestamp_period()),
            current: None,
            full: false,
            frame: 0,
            ready: Vec::new(),
            not_kept: 0,
            failed: 0,
        })
    }

    /// The two queries of a pass labelled `label` in this frame's slot, or `None` when the
    /// frame is not timed (no free slot) or its passes are used up.
    fn reserve(&mut self, label: Cow<'static, str>) -> Option<(usize, u32, u32)> {
        if self.full {
            return None;
        }
        let at = match self.current {
            Some(at) => at,
            None => {
                let free = self
                    .slots
                    .iter()
                    .position(|slot| slot.state.load(Ordering::Acquire) == FREE);
                let Some(at) = free else {
                    self.full = true;
                    self.not_kept += 1;
                    return None;
                };
                let slot = &mut self.slots[at];
                slot.pending.clear();
                slot.next = 0;
                slot.dropped = 0;
                slot.resolved = false;
                slot.frame = self.frame;
                self.current = Some(at);
                at
            }
        };
        let slot = &mut self.slots[at];
        if slot.next + 2 > self.max_passes * 2 {
            slot.dropped += 1;
            return None;
        }
        let begin = slot.next;
        slot.next += 2;
        slot.pending.push((label, begin, begin + 1));
        Some((at, begin, begin + 1))
    }

    /// Where a render pass labelled `label` writes its timestamps: for
    /// `RenderTargets::timestamps`. `None` when this pass is not timed.
    pub fn render_pass(
        &mut self,
        label: impl Into<Cow<'static, str>>,
    ) -> Option<RenderPassTimestampWrites<'_>> {
        let (at, begin, end) = self.reserve(label.into())?;
        Some(RenderPassTimestampWrites {
            query_set: &self.slots[at].queries,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// As `render_pass`, for `ComputePassDescriptor::timestamp_writes`.
    pub fn compute_pass(
        &mut self,
        label: impl Into<Cow<'static, str>>,
    ) -> Option<ComputePassTimestampWrites<'_>> {
        let (at, begin, end) = self.reserve(label.into())?;
        Some(ComputePassTimestampWrites {
            query_set: &self.slots[at].queries,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Records the frame's resolve and its copy to the readback buffer: once a frame, in the
    /// encoder submitted last, after its last timed pass. A frame may be several submissions.
    pub fn resolve(&mut self, encoder: &mut CommandEncoder) {
        let Some(at) = self.current else {
            return;
        };
        let slot = &mut self.slots[at];
        if slot.next == 0 || slot.resolved {
            return;
        }
        let bytes = u64::from(slot.next) * 8;
        encoder.resolve_query_set(&slot.queries, 0..slot.next, &slot.resolve, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, bytes);
        slot.resolved = true;
    }

    /// Forgets the frame being recorded: for a frame that is never submitted, or when timing is
    /// switched off part way. Its slot stays free and no report comes of it.
    ///
    /// The slot is free at once, so the next frame may write the same queries: call this only
    /// when the frame's timed passes are never submitted, or the GPU has finished them. The same
    /// holds for `end_frame` on a frame that was not resolved.
    pub fn discard_frame(&mut self) {
        if let Some(at) = self.current.take() {
            let slot = &mut self.slots[at];
            slot.pending.clear();
            slot.next = 0;
            slot.resolved = false;
        }
        self.full = false;
    }

    /// Ends the frame, after the encoder `resolve` recorded into is submitted: asks for its
    /// timestamps and looks once for those of earlier frames. Never waits. A frame that was not
    /// resolved is forgotten, as by `discard_frame`.
    pub fn end_frame(&mut self, device: &Device) {
        self.ask();
        let _ = device.poll(PollType::Poll);
        self.collect();
    }

    /// Ends the frame as `end_frame` and waits until the GPU has done it: this frame's report,
    /// or `None` when it was not timed. Reports of earlier frames stay for `take_reports`.
    /// The wait stops the CPU until the GPU is idle, so a program that calls this every frame
    /// measures passes that never run beside the next frame's CPU work.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_report(&mut self, device: &Device) -> Option<FrameReport> {
        let frame = self.frame;
        let asked = self.ask();
        if !asked {
            return None;
        }
        let _ = device.poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        self.collect();
        let at = self.ready.iter().position(|report| report.frame == frame)?;
        Some(self.ready.remove(at))
    }

    /// The reports that have come back since the last call, oldest first.
    pub fn take_reports(&mut self) -> Vec<FrameReport> {
        self.collect();
        let mut reports = std::mem::take(&mut self.ready);
        reports.sort_by_key(|report| report.frame);
        reports
    }

    /// Frames whose passes were not timed because every slot was still on its way back.
    pub fn frames_not_kept(&self) -> u64 {
        self.not_kept
    }

    /// Frames whose readback the device refused: no report came of them.
    pub fn readbacks_failed(&self) -> u64 {
        self.failed
    }

    /// Asks for the current frame's readback and starts the next frame. Whether it asked.
    fn ask(&mut self) -> bool {
        self.full = false;
        self.frame += 1;
        let Some(at) = self.current.take() else {
            return false;
        };
        let slot = &mut self.slots[at];
        if !slot.resolved {
            slot.pending.clear();
            slot.next = 0;
            return false;
        }
        slot.state.store(MAPPING, Ordering::Release);
        let state = slot.state.clone();
        slot.readback
            .slice(0..u64::from(slot.next) * 8)
            .map_async(MapMode::Read, move |result| {
                let to = if result.is_ok() { MAPPED } else { FAILED };
                state.store(to, Ordering::Release);
            });
        true
    }

    /// Reads every slot whose map has answered into `ready`, and frees it.
    fn collect(&mut self) {
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                MAPPED => {
                    let data = slot
                        .readback
                        .slice(0..u64::from(slot.next) * 8)
                        .get_mapped_range()
                        .to_vec();
                    slot.readback.unmap();
                    let pending = std::mem::take(&mut slot.pending);
                    let mut report = report_of(&data, pending, self.period_ns);
                    report.frame = slot.frame;
                    report.dropped = slot.dropped;
                    self.ready.push(report);
                    slot.resolved = false;
                    slot.state.store(FREE, Ordering::Release);
                }
                FAILED => {
                    self.failed += 1;
                    slot.pending.clear();
                    slot.resolved = false;
                    slot.state.store(FREE, Ordering::Release);
                }
                _ => {}
            }
        }
    }
}

/// Whether a resolved timestamp is one the GPU wrote: not 0 (never written) and not all ones
/// (the device could not take it).
fn written(tick: u64) -> bool {
    tick != 0 && tick != u64::MAX
}

/// A frame's report from its resolved timestamps (`data`, 8 bytes a query, in ticks of
/// `period_ns` nanoseconds). Times are counted from the earliest beginning among the passes
/// kept: the ticks themselves are large, and the period is a single-precision number.
fn report_of(
    data: &[u8],
    pending: Vec<(Cow<'static, str>, u32, u32)>,
    period_ns: f64,
) -> FrameReport {
    let tick = |index: u32| -> Option<u64> {
        let at = index as usize * 8;
        let bytes = data.get(at..at + 8)?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    };
    let mut kept = Vec::with_capacity(pending.len());
    let mut skipped = 0;
    for (label, begin, end) in pending {
        match (tick(begin), tick(end)) {
            // A timestamp that was never written reads 0, and one the device could not take
            // reads all ones (Metal). Either as a beginning would become the frame's earliest
            // tick and put every other time of the report out by hours.
            (Some(begin), Some(end)) if written(begin) && written(end) && end > begin => {
                kept.push((label, begin, end))
            }
            _ => skipped += 1,
        }
    }
    let first = kept.iter().map(|(_, begin, _)| *begin).min().unwrap_or(0);
    let ns = |ticks: u64| ((ticks - first) as f64 * period_ns).round() as u64;
    FrameReport {
        frame: 0,
        passes: kept
            .into_iter()
            .map(|(label, begin, end)| PassTime {
                label,
                begin_ns: ns(begin),
                end_ns: ns(end),
            })
            .collect(),
        dropped: 0,
        skipped,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::gpu;

    fn ticks(values: &[u64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn spans_together_count_an_overlap_once() {
        assert_eq!(union_ns(&[]), 0);
        assert_eq!(union_ns(&[(0, 10), (5, 20)]), 20);
        assert_eq!(union_ns(&[(30, 40), (0, 10)]), 20);
        assert_eq!(union_ns(&[(0, 10), (2, 3), (10, 12)]), 12);
        // An empty or backwards span adds nothing.
        assert_eq!(union_ns(&[(7, 7), (9, 4)]), 0);
    }

    #[test]
    fn a_report_is_relative_to_its_first_pass_and_says_what_it_left_out() {
        // Ticks of 2.5 ns, far from zero. The second pass never wrote its end.
        let base = 1u64 << 60;
        // Then a beginning never written, and an end the device could not take.
        let data = ticks(&[
            base + 100,
            base + 300,
            base + 400,
            0,
            base + 40,
            base + 140,
            0,
            base + 500,
            base + 10,
            u64::MAX,
        ]);
        let pending = vec![
            (Cow::Borrowed("a"), 0, 1),
            (Cow::Borrowed("unwritten"), 2, 3),
            (Cow::Borrowed("a"), 4, 5),
            (Cow::Borrowed("no beginning"), 6, 7),
            (Cow::Borrowed("an end not taken"), 8, 9),
            (Cow::Borrowed("past the data"), 10, 11),
        ];
        let report = report_of(&data, pending, 2.5);
        assert_eq!(report.skipped, 4);
        // The same label twice stays two entries, in the order asked.
        let passes: Vec<(&str, u64, u64)> = report
            .passes
            .iter()
            .map(|pass| (pass.label.as_ref(), pass.begin_ns, pass.end_ns))
            .collect();
        assert_eq!(passes, [("a", 150, 650), ("a", 0, 250)]);
        assert_eq!(report.busy_ns(), 650);
    }

    /// A device with timestamp queries, on whichever backend the build has.
    fn timing_device() -> Option<(gpu::Device, gpu::Queue)> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
            ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok();
        let Some(adapter) = adapter else {
            crate::test_device::proved_nothing("pass timings: no device");
            return None;
        };
        if !adapter.features().contains(gpu::Features::TIMESTAMP_QUERY) {
            eprintln!("skip: pass timings: this adapter has no timestamp queries");
            return None;
        }
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("pass timings"),
            required_features: gpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .ok()
    }

    /// A triangle over half the target, and a compute shader that writes a buffer: a pass that
    /// only clears has no vertex or fragment work, and Metal never writes its end.
    const SHADER: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0));
    return vec4<f32>(corners[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    words[id.x] = id.x;
}
";

    fn shader(device: &gpu::Device) -> gpu::ShaderModule {
        device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("timed"),
            source: gpu::ShaderSource::Wgsl(SHADER.into()),
        })
    }

    fn triangle(device: &gpu::Device, format: gpu::TextureFormat) -> gpu::RenderPipeline {
        let module = shader(device);
        device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("timed"),
            layout: None,
            vertex: gpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: gpu::MultisampleState::default(),
            fragment: Some(gpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// One frame of `passes` draws, each timed under `frame`'s own label, and submitted.
    fn frame(
        timings: &mut PassTimings,
        device: &gpu::Device,
        queue: &gpu::Queue,
        (view, pipeline): (&gpu::TextureView, &gpu::RenderPipeline),
        frame: u64,
        passes: u32,
    ) {
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("timed"),
        });
        for pass in 0..passes {
            let color = [Some(gpu::ColorTarget::new(
                view,
                gpu::LoadOp::Clear(gpu::Color::RED),
                gpu::StoreOp::Store,
            ))];
            let timestamps = timings.render_pass(format!("frame {frame} pass {pass}"));
            assert!(
                timestamps.is_some(),
                "frame {frame}: pass {pass} is not timed"
            );
            // The pass ends where it goes out of scope.
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("timed"),
                color: &color,
                depth: None,
                timestamps,
            });
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
        }
        timings.resolve(&mut encoder);
        queue.submit([encoder.finish()]);
    }

    /// Checks `report` against the frame it says it is: `frame + 1` passes were asked, every
    /// pass kept carries that frame's label, in order, and ends after it begins.
    fn check(report: &FrameReport) -> usize {
        let asked = report.frame as usize % 4 + 1;
        assert_eq!(report.dropped, 0, "{report:?}");
        assert_eq!(
            report.passes.len() + report.skipped as usize,
            asked,
            "{report:?}"
        );
        let mut last = None;
        for pass in &report.passes {
            let prefix = format!("frame {} pass ", report.frame);
            let index: u32 = pass
                .label
                .strip_prefix(&prefix)
                .unwrap_or_else(|| panic!("a pass of another frame in {report:?}"))
                .parse()
                .expect("a pass number");
            assert!(last < Some(index), "out of order: {report:?}");
            last = Some(index);
            assert!(pass.end_ns > pass.begin_ns, "{report:?}");
        }
        let sum: u64 = report.passes.iter().map(|p| p.end_ns - p.begin_ns).sum();
        assert!(report.busy_ns() <= sum, "{report:?}");
        report.passes.len()
    }

    /// Four frames without a wait between them, each with another number of passes, twice over
    /// so every slot is used again: each report holds its own frame's passes and no other's.
    #[test]
    fn frames_in_flight_keep_their_own_timestamps() {
        let Some((device, queue)) = timing_device() else {
            return;
        };
        let usage = gpu::TextureUsages::RENDER_ATTACHMENT;
        let target = super::super::resolve_tests::target(&device, 1, usage);
        let view = target.create_view(&Default::default());
        let pipeline = triangle(&device, target.format());
        let drawn = (&view, &pipeline);
        let mut timings = PassTimings::with_slots(&device, &queue, 8, 4).expect("the feature");

        let mut reports = Vec::new();
        for round in 0..2u64 {
            for frame_in_round in 0..4u64 {
                let number = round * 4 + frame_in_round;
                frame(
                    &mut timings,
                    &device,
                    &queue,
                    drawn,
                    number,
                    number as u32 % 4 + 1,
                );
                timings.end_frame(&device);
            }
            let _ = device.poll(gpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            reports.extend(timings.take_reports());
        }
        assert_eq!(timings.frames_not_kept(), 0);
        assert_eq!(timings.readbacks_failed(), 0);
        let frames: Vec<u64> = reports.iter().map(|report| report.frame).collect();
        assert_eq!(frames, [0, 1, 2, 3, 4, 5, 6, 7]);
        let kept: usize = reports.iter().map(check).sum();
        assert!(
            kept > 0,
            "no pass of any frame had an end after its beginning"
        );
        eprintln!("pass timings: {kept} of 20 passes timed over 8 frames");

        // A frame past the slots, with none read back, is counted and not timed; a discarded
        // frame leaves no report; a waited frame gives its own.
        let mut timings = PassTimings::with_slots(&device, &queue, 8, 1).expect("the feature");
        frame(&mut timings, &device, &queue, drawn, 0, 1);
        timings.ask();
        assert!(timings.render_pass("no slot").is_none());
        assert_eq!(timings.frames_not_kept(), 1);
        timings.discard_frame();
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        assert_eq!(timings.take_reports().len(), 1);
        assert!(timings.render_pass("thrown away").is_some());
        timings.discard_frame();
        frame(&mut timings, &device, &queue, drawn, 1, 2);
        let waited = timings.wait_report(&device).expect("this frame's report");
        assert_eq!(waited.frame, 1);
        check(&waited);
    }

    /// A compute pass is timed as a render pass is.
    #[test]
    fn a_compute_pass_is_timed() {
        let Some((device, queue)) = timing_device() else {
            return;
        };
        let module = shader(&device);
        let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("timed"),
            layout: None,
            module: &module,
            entry_point: Some("cs"),
            compilation_options: Default::default(),
            cache: None,
        });
        let words = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("timed"),
            size: 64 * 64 * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("timed"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: words.as_entire_binding(),
            }],
        });
        let mut timings = PassTimings::new(&device, &queue, 1).expect("the feature");
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("timed"),
                timestamp_writes: timings.compute_pass("compute"),
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(64, 1, 1);
        }
        assert!(timings.compute_pass("one too many").is_none());
        timings.resolve(&mut encoder);
        queue.submit([encoder.finish()]);
        let report = timings.wait_report(&device).expect("this frame's report");
        assert_eq!(
            (report.passes.len(), report.skipped, report.dropped),
            (1, 0, 1),
            "{report:?}"
        );
        eprintln!("pass timings: compute {} ns", report.busy_ns());
    }
}
