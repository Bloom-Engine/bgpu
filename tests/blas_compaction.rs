//! Compaction of a mesh's acceleration structure (`Blas::compacted_size`,
//! `CommandEncoder::compact_blas`): it gets smaller, rays hit it exactly as they hit the one it
//! was made from, that one is freed, with nothing waited for in between, and nothing changes for a
//! structure that did not ask or that is refitted.
//!
//! `BGPU_COMPACTION_SIDE` sets the ground's vertices along a side (256), to measure sizes.
//!
//! Without ray queries on the adapter the tests say so and pass, unless `BGPU_REQUIRE_RAY_QUERY=1`.

mod common;

use bgpu::gpu;
use bgpu::gpu::util::{BufferInitDescriptor, DeviceExt};
use gpu::{AccelerationStructureFlags as Flags, CompactBlasError};
use std::sync::Mutex;

/// The counts of memory are the process's: one test at a time.
static ONE: Mutex<()> = Mutex::new(());

const RAYS: u32 = 4096;
/// `t`, the triangle and the two barycentrics of each ray, as bits.
const HITS: u64 = RAYS as u64 * 16;

const TRACE: &str = r#"
enable wgpu_ray_query;

@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> hits: array<vec4<u32>>;

@compute @workgroup_size(64) fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    // Off the grid's edges, some past its border, slanted.
    let at = vec2<f32>(f32(id.x % 64u), f32(id.x / 64u)) * 0.01673 - vec2<f32>(0.0131, 0.0177);
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(0u, 0xFFu, 0.0, 100.0, vec3<f32>(at, 0.0), vec3<f32>(0.013, 0.007, 1.0)));
    loop {
        if (!rayQueryProceed(&query)) { break; }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    if (hit.kind == 0u) {
        hits[id.x] = vec4<u32>(0xffffffffu);
    } else {
        hits[id.x] = vec4<u32>(bitcast<u32>(hit.t), hit.primitive_index,
            bitcast<u32>(hit.barycentrics.x), bitcast<u32>(hit.barycentrics.y));
    }
}
"#;

struct Rig {
    device: gpu::Device,
    queue: gpu::Queue,
    pipeline: gpu::ComputePipeline,
    vertices: gpu::Buffer,
    indices: gpu::Buffer,
    size: gpu::BlasTriangleGeometrySizeDescriptor,
    name: String,
}

impl Rig {
    fn new() -> Option<Self> {
        let adapter = common::adapter_with(|_| {})?;
        let info = adapter.get_info();
        let rays = gpu::Features::EXPERIMENTAL_RAY_QUERY;
        if !adapter.features().contains(rays) {
            assert!(
                std::env::var("BGPU_REQUIRE_RAY_QUERY").as_deref() != Ok("1"),
                "{} offers no ray queries, and BGPU_REQUIRE_RAY_QUERY=1",
                info.name
            );
            eprintln!(
                "skip: {} offers no ray queries; the test proved nothing",
                info.name
            );
            return None;
        }
        let limits = gpu::Limits::default().using_acceleration_structure_values(adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_features: rays,
            experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
            required_limits: gpu::Limits {
                max_buffer_size: adapter.limits().max_buffer_size,
                ..limits
            },
            ..Default::default()
        }))
        .expect("a device with ray queries");
        let side: u32 = std::env::var("BGPU_COMPACTION_SIDE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let mut vertices = Vec::with_capacity((side * side) as usize);
        for i in 0..side * side {
            let at = |n: u32| n as f32 / (side - 1) as f32;
            let (x, y) = (at(i % side), at(i / side));
            vertices.push([x, y, 2.0 + 0.3 * (9.0 * x).sin() * (7.0 * y).cos()]);
        }
        let mut indices: Vec<u32> = Vec::new();
        for y in 0..side - 1 {
            for at in (0..side - 1).map(|x| y * side + x) {
                indices.extend([at, at + 1, at + side, at + 1, at + side + 1, at + side]);
            }
        }
        let buffer = |label, contents| {
            device.create_buffer_init(&BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: gpu::BufferUsages::BLAS_INPUT,
            })
        };
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("trace"),
            source: gpu::ShaderSource::Wgsl(TRACE.into()),
        });
        let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("trace"),
            layout: None,
            module: &module,
            entry_point: Some("trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            pipeline,
            vertices: buffer("ground", bytemuck::cast_slice(&vertices)),
            indices: buffer("ground indices", bytemuck::cast_slice(&indices)),
            size: gpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: gpu::VertexFormat::Float32x3,
                vertex_count: side * side,
                index_format: Some(gpu::IndexFormat::Uint32),
                index_count: Some(indices.len() as u32),
                flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
            },
            name: format!("{} ({:?})", info.name, info.backend),
            device,
            queue,
        })
    }

    fn blas(&self, flags: Flags, update_mode: gpu::AccelerationStructureUpdateMode) -> gpu::Blas {
        self.device.create_blas(
            &gpu::CreateBlasDescriptor {
                label: Some("ground"),
                flags: flags | Flags::PREFER_FAST_TRACE,
                update_mode,
            },
            gpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![self.size.clone()],
            },
        )
    }

    fn static_blas(&self, flags: Flags) -> gpu::Blas {
        self.blas(flags, gpu::AccelerationStructureUpdateMode::Build)
    }

    fn scene(&self) -> gpu::Tlas {
        self.device.create_tlas(&gpu::CreateTlasDescriptor {
            label: Some("scene"),
            max_instances: 1,
            flags: Flags::PREFER_FAST_TRACE,
            update_mode: gpu::AccelerationStructureUpdateMode::Build,
        })
    }

    fn encoder(&self) -> gpu::CommandEncoder {
        self.device
            .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None })
    }

    fn entry<'a>(&'a self, blas: &'a gpu::Blas) -> gpu::BlasBuildEntry<'a> {
        gpu::BlasBuildEntry {
            blas,
            geometry: gpu::BlasGeometries::TriangleGeometries(vec![gpu::BlasTriangleGeometry {
                size: &self.size,
                vertex_buffer: &self.vertices,
                first_vertex: 0,
                vertex_stride: 12,
                index_buffer: Some(&self.indices),
                first_index: Some(0),
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }
    }

    /// Traces `scene`; the hits come in the buffer returned.
    fn trace(&self, encoder: &mut gpu::CommandEncoder, scene: &gpu::Tlas) -> gpu::Buffer {
        let buffer = |usage| {
            self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("hits"),
                size: HITS,
                usage,
                mapped_at_creation: false,
            })
        };
        let hits = buffer(gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC);
        let read = buffer(gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST);
        let group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("trace"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::AccelerationStructure(scene),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: hits.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(RAYS / 64, 1, 1);
        drop(pass);
        encoder.copy_buffer_to_buffer(&hits, 0, &read, 0, HITS);
        read
    }

    fn read(&self, buffer: &gpu::Buffer) -> Vec<[u32; 4]> {
        let (send, receive) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(gpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        self.wait();
        receive.recv().expect("the callback").expect("mapped");
        let data = buffer.slice(..).get_mapped_range();
        data.chunks_exact(16)
            .map(bytemuck::pod_read_unaligned)
            .collect()
    }

    fn wait(&self) {
        let _ = self.device.poll(gpu::PollType::wait_indefinitely());
    }

    /// The GPU idle, and everything dropped so far freed.
    fn settle(&self) {
        for _ in 0..3 {
            self.queue.submit([self.encoder().finish()]);
            self.wait();
        }
    }

    /// Live bytes of meshes' structures; of all buffers, structures among them, on a backend that
    /// does not count by kind.
    fn live(&self) -> i64 {
        match self.device.memory_report().live(gpu::memory::Kind::Blas) {
            Some(bytes) => bytes as i64,
            None => self.device.get_internal_counters().hal.buffer_memory.read() as i64,
        }
    }
}

const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

#[test]
fn a_compacted_mesh_is_smaller_and_is_hit_as_before() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(rig) = Rig::new() else { return };
    let blas = rig.static_blas(Flags::ALLOW_COMPACTION);
    let mut scene = rig.scene();
    scene.set(0, Some(gpu::TlasInstance::new(&blas, IDENTITY, 0, 0xff)));

    // Recorded, not submitted: no size, and compacting is refused, not waited for.
    let mut encoder = rig.encoder();
    encoder.build_acceleration_structures([rig.entry(&blas)], &scene);
    assert_eq!(blas.compacted_size(), None);
    assert_eq!(
        encoder.compact_blas(&blas).err(),
        Some(CompactBlasError::NotReady)
    );
    let before = rig.trace(&mut encoder, &scene);
    rig.queue.submit([encoder.finish()]);
    let before = rig.read(&before);
    let hit = before.iter().filter(|hit| hit[1] != u32::MAX).count();
    assert!(
        hit > RAYS as usize / 2 && hit < RAYS as usize,
        "{hit} rays hit: some must, and some must miss"
    );

    // Known without a wait of its own, once the submission is done.
    rig.settle();
    let small = blas.compacted_size().expect("the size, the GPU being done");
    let large = blas.size();
    assert!(small <= large, "{small} of {large} bytes");

    // A frame that traces the old one is in flight while the next one replaces it.
    let with_old = rig.live();
    let mut encoder = rig.encoder();
    let in_flight = rig.trace(&mut encoder, &scene);
    rig.queue.submit([encoder.finish()]);
    let mut encoder = rig.encoder();
    let compacted = encoder.compact_blas(&blas).expect("compacted");
    scene.set(
        0,
        Some(gpu::TlasInstance::new(&compacted, IDENTITY, 0, 0xff)),
    );
    drop(blas);
    encoder.build_acceleration_structures([], &scene);
    let after = rig.trace(&mut encoder, &scene);
    rig.queue.submit([encoder.finish()]);
    assert_eq!(rig.read(&in_flight), before, "the frame in flight");
    assert_eq!(rig.read(&after), before, "bit for bit as before");

    // The old one is gone: what is live fell by the difference.
    rig.settle();
    let made = compacted.size();
    assert!(made <= large, "{made} of {large} bytes");
    let fell = with_old - rig.live();
    // Vulkan and Direct3D 12 count what the hits were read through as well.
    let others = 4 * HITS as i64 + (256 << 10);
    let counts_meshes = rig
        .device
        .memory_report()
        .live(gpu::memory::Kind::Blas)
        .is_some();
    let room = if counts_meshes { 0 } else { others };
    let expected = large as i64 - made as i64;
    assert!(
        (fell - expected).abs() <= room,
        "live bytes fell by {fell}, not {expected}"
    );
    if cfg!(target_os = "macos") {
        assert!(made < large, "Metal compacts: {made} of {large} bytes");
    }

    // Traced again with the old one freed; compacted once only.
    let mut encoder = rig.encoder();
    encoder.build_acceleration_structures([], &scene);
    let again = rig.trace(&mut encoder, &scene);
    assert_eq!(compacted.compacted_size(), None);
    assert_eq!(
        encoder.compact_blas(&compacted).err(),
        Some(CompactBlasError::AlreadyCompacted)
    );
    rig.queue.submit([encoder.finish()]);
    assert_eq!(rig.read(&again), before, "with the old one freed");
    eprintln!(
        "blas compaction: ok ({}: {} triangles, {large} to {made} bytes, {:.0} %)",
        rig.name,
        rig.size.index_count.unwrap_or(0) / 3,
        100.0 * made as f64 / large as f64
    );
}

/// Not asked for, refitted, given up or built again: no size, and compaction refused.
#[test]
fn compaction_is_refused_where_it_does_not_apply() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(rig) = Rig::new() else { return };
    let plain = rig.static_blas(Flags::empty());
    let refitted = rig.blas(
        Flags::ALLOW_COMPACTION | Flags::ALLOW_UPDATE,
        gpu::AccelerationStructureUpdateMode::PreferUpdate,
    );
    let asked = rig.static_blas(Flags::ALLOW_COMPACTION);
    let mut scene = rig.scene();
    // Not left empty: a scene of no instances ended the process in WARP (an integer division by
    // zero, 0xc0000094).
    scene.set(0, Some(gpu::TlasInstance::new(&asked, IDENTITY, 0, 0xff)));
    let build = |meshes: &[&gpu::Blas]| {
        let mut encoder = rig.encoder();
        encoder.build_acceleration_structures(meshes.iter().map(|m| rig.entry(m)), &scene);
        encoder
    };

    // An encoder given up: its build never ran.
    drop(build(&[&asked]));
    rig.settle();
    assert_eq!(asked.compacted_size(), None);

    rig.queue
        .submit([build(&[&plain, &refitted, &asked]).finish()]);
    rig.settle();
    let mut encoder = rig.encoder();
    for (blas, why) in [
        (&plain, CompactBlasError::NotAllowed),
        (&refitted, CompactBlasError::Updatable),
    ] {
        assert_eq!(blas.compacted_size(), None);
        assert_eq!(encoder.compact_blas(blas).err(), Some(why));
    }
    drop(encoder);
    assert!(asked.compacted_size().is_some());

    // Built again: the size is unknown until that build is done.
    let again = build(&[&asked]);
    assert_eq!(asked.compacted_size(), None);
    rig.queue.submit([again.finish()]);
    rig.settle();
    assert!(asked.compacted_size().is_some());
    eprintln!("blas compaction, refusals: ok");
}
