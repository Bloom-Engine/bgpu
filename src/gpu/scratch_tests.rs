//! The memory acceleration structures are built in (`scratch.rs`), on the build's backend: meshes
//! built in groups are hit exactly as meshes built all at once, a load's memory is given back,
//! steady refits make no buffer, and an encoder given up or held open for long changes nothing.
//!
//! Without ray queries on the adapter the tests say so and pass, unless `BGPU_REQUIRE_RAY_QUERY=1`.

use crate::gpu;
use crate::gpu::scratch::{LIMIT_HERE, UNUSED_FOR};
use crate::gpu::util::{BufferInitDescriptor, DeviceExt};
use gpu::AccelerationStructureFlags as Flags;
use gpu::AccelerationStructureUpdateMode as Update;

const RAYS: u32 = 4096;
const HITS: u64 = RAYS as u64 * 16;

/// Rays up through a row of meshes, one unit wide each and of 64 x 64 squares. Each ray is well
/// inside a triangle: which of two triangles is hit on the edge they share is not the same in two
/// builds of the same mesh.
const TRACE: &str = r#"
enable wgpu_ray_query;

@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> hits: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> meshes: vec4<u32>;

@compute @workgroup_size(64) fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let square = vec2<f32>(f32(id.x * 7u % 64u), f32(id.x / 64u));
    let at = (square + vec2<f32>(0.23, 0.41)) / 64.0;
    let origin = vec3<f32>(f32(id.x % meshes.x) + at.x, at.y, 0.0);
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(0u, 0xFFu, 0.0, 100.0, origin, vec3<f32>(0.0, 0.0, 1.0)));
    loop {
        if (!rayQueryProceed(&query)) { break; }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    if (hit.kind == 0u) {
        hits[id.x] = vec4<u32>(0xffffffffu);
    } else {
        hits[id.x] = vec4<u32>(bitcast<u32>(hit.t), hit.primitive_index,
            hit.instance_custom_data, bitcast<u32>(hit.barycentrics.x));
    }
}
"#;

struct Rig {
    device: gpu::Device,
    queue: gpu::Queue,
    pipeline: gpu::ComputePipeline,
    name: String,
}

/// A wavy square of `side` vertices a side.
struct Ground {
    vertices: gpu::Buffer,
    indices: gpu::Buffer,
    size: gpu::BlasTriangleGeometrySizeDescriptor,
}

impl Rig {
    fn new() -> Option<Self> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
            ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()));
        let adapter = crate::test_device::found("build scratch", adapter.ok())?;
        let info = adapter.get_info();
        let rays = gpu::Features::EXPERIMENTAL_RAY_QUERY;
        if !adapter.features().contains(rays) {
            assert!(
                std::env::var("BGPU_REQUIRE_RAY_QUERY").as_deref() != Ok("1"),
                "{} offers no ray queries, and BGPU_REQUIRE_RAY_QUERY=1",
                info.name
            );
            eprintln!("skip: {} offers no ray queries; proved nothing", info.name);
            return None;
        }
        let limits = gpu::Limits::default().using_acceleration_structure_values(adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_features: rays | (adapter.features() & gpu::Features::TIMESTAMP_QUERY),
            experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
            required_limits: gpu::Limits {
                max_buffer_size: adapter.limits().max_buffer_size,
                ..limits
            },
            ..Default::default()
        }))
        .expect("a device with ray queries");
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
            name: format!("{} ({:?})", info.name, info.backend),
            device,
            queue,
        })
    }

    fn ground(&self, side: u32) -> Ground {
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
            self.device.create_buffer_init(&BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: gpu::BufferUsages::BLAS_INPUT,
            })
        };
        Ground {
            vertices: buffer("ground", bytemuck::cast_slice(&vertices)),
            indices: buffer("ground indices", bytemuck::cast_slice(&indices)),
            size: gpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: gpu::VertexFormat::Float32x3,
                vertex_count: side * side,
                index_format: Some(gpu::IndexFormat::Uint32),
                index_count: Some(indices.len() as u32),
                flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
            },
        }
    }

    fn blas(&self, ground: &Ground, refits: bool) -> gpu::Blas {
        let (flags, update_mode) = match refits {
            true => (Flags::ALLOW_UPDATE, Update::PreferUpdate),
            false => (Flags::PREFER_FAST_TRACE, Update::Build),
        };
        self.device.create_blas(
            &gpu::CreateBlasDescriptor {
                label: Some("ground"),
                flags,
                update_mode,
            },
            gpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![ground.size.clone()],
            },
        )
    }

    /// The meshes in a row.
    fn scene(&self, meshes: &[gpu::Blas]) -> gpu::Tlas {
        let mut scene = self.device.create_tlas(&gpu::CreateTlasDescriptor {
            label: Some("scene"),
            max_instances: meshes.len() as u32,
            flags: Flags::PREFER_FAST_TRACE,
            update_mode: Update::Build,
        });
        for (i, mesh) in meshes.iter().enumerate() {
            let at = [
                1.0, 0.0, 0.0, i as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ];
            scene.set(i, Some(gpu::TlasInstance::new(mesh, at, i as u32, 0xff)));
        }
        scene
    }

    fn encoder(&self) -> gpu::CommandEncoder {
        self.device
            .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None })
    }

    fn poll(&self) {
        let _ = self.device.poll(gpu::PollType::Poll);
    }

    fn wait(&self) {
        let _ = self.device.poll(gpu::PollType::wait_indefinitely());
    }

    /// `frames` empty frames.
    fn pass_time(&self, frames: u32) {
        for _ in 0..frames {
            self.queue.submit([self.encoder().finish()]);
            self.wait();
        }
    }

    /// Traces `scene`, of `meshes` meshes, submits, and reads the hits.
    fn hits(
        &self,
        mut encoder: gpu::CommandEncoder,
        scene: &gpu::Tlas,
        meshes: usize,
    ) -> Vec<[u32; 4]> {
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
        let count = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("meshes"),
            contents: bytemuck::cast_slice(&[meshes as u32, 0, 0, 0]),
            usage: gpu::BufferUsages::UNIFORM,
        });
        let entry = |binding, resource| gpu::BindGroupEntry { binding, resource };
        let group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("trace"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, gpu::BindingResource::AccelerationStructure(scene)),
                entry(1, hits.as_entire_binding()),
                entry(2, count.as_entire_binding()),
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
        self.queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(gpu::MapMode::Read, |result| result.expect("mapped"));
        self.wait();
        let data = read.slice(..).get_mapped_range();
        data.chunks_exact(16)
            .map(bytemuck::pod_read_unaligned)
            .collect()
    }
}

impl Ground {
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
}

/// Builds recorded by this thread stay within `limit` bytes of scratch memory, until dropped.
struct Limit;

impl Limit {
    fn of(limit: u64) -> Self {
        LIMIT_HERE.set(Some(limit));
        Self
    }
}

impl Drop for Limit {
    fn drop(&mut self) {
        LIMIT_HERE.set(None);
    }
}

fn build(encoder: &mut gpu::CommandEncoder, ground: &Ground, meshes: &[gpu::Blas], to: &gpu::Tlas) {
    encoder.build_acceleration_structures(meshes.iter().map(|m| ground.entry(m)), to);
}

/// Twelve meshes built and refitted all at once, in groups and one by one are hit alike, with
/// three submissions in flight that use the same few buffers.
#[test]
fn meshes_built_in_groups_are_hit_as_built_at_once() {
    let Some(rig) = Rig::new() else { return };
    let ground = rig.ground(65);
    const MESHES: usize = 12;
    let mut all = Vec::new();
    // No limit; one of about a few meshes on every backend; every mesh alone.
    for limit in [u64::MAX, 4 << 20, 0] {
        let _limit = Limit::of(limit);
        for refits in [false, true] {
            let frames: Vec<_> = (0..3)
                .map(|_| {
                    let meshes: Vec<_> = (0..MESHES).map(|_| rig.blas(&ground, refits)).collect();
                    let scene = rig.scene(&meshes);
                    for _ in 0..1 + u32::from(refits) {
                        let mut encoder = rig.encoder();
                        build(&mut encoder, &ground, &meshes, &scene);
                        rig.queue.submit([encoder.finish()]);
                    }
                    (meshes, scene)
                })
                .collect();
            for (meshes, scene) in &frames {
                all.push(rig.hits(rig.encoder(), scene, meshes.len()));
            }
        }
    }
    let missed = all[0].iter().filter(|hit| hit[0] == u32::MAX).count();
    assert_eq!(missed, 0, "every ray is above a mesh");
    let named: std::collections::HashSet<_> = all[0].iter().map(|hit| hit[2]).collect();
    assert_eq!(named.len(), MESHES);
    // Structures that are refitted are built with other flags: compared among themselves.
    for (i, hits) in all.iter().enumerate() {
        let as_built_at_once = &all[i % 6 / 3 * 3];
        assert!(hits == as_built_at_once, "scene {i} is hit otherwise");
    }
    println!("build scratch, groups: ok ({})", rig.name);
}

/// An encoder given up gives its memory back unused; one held open for long keeps it from being
/// freed or lent again, and what it built is right.
#[test]
fn an_encoder_given_up_or_held_open_does_no_harm() {
    let Some(rig) = Rig::new() else { return };
    let ground = rig.ground(65);
    let _limit = Limit::of(4 << 20);
    let meshes: Vec<_> = (0..4).map(|_| rig.blas(&ground, false)).collect();
    let scene = rig.scene(&meshes);
    let mut encoder = rig.encoder();
    build(&mut encoder, &ground, &meshes, &scene);
    rig.queue.submit([encoder.finish()]);
    let right = rig.hits(rig.encoder(), &scene, 4);

    for finished in [false, true] {
        let mut encoder = rig.encoder();
        build(&mut encoder, &ground, &meshes, &scene);
        if finished {
            drop(encoder.finish());
        } else {
            drop(encoder);
        }
        let others: Vec<_> = (0..4).map(|_| rig.blas(&ground, false)).collect();
        let scene = rig.scene(&others);
        let mut encoder = rig.encoder();
        build(&mut encoder, &ground, &others, &scene);
        assert!(rig.hits(encoder, &scene, 4) == right, "after one given up");
    }

    let held: Vec<_> = (0..4).map(|_| rig.blas(&ground, false)).collect();
    let held_scene = rig.scene(&held);
    let mut open = rig.encoder();
    build(&mut open, &ground, &held, &held_scene);
    for _ in 0..UNUSED_FOR + 10 {
        let mut encoder = rig.encoder();
        build(&mut encoder, &ground, &meshes[..1], &scene);
        rig.queue.submit([encoder.finish()]);
    }
    assert!(rig.hits(open, &held_scene, 4) == right, "held open");
    println!("build scratch, encoders: ok ({})", rig.name);
}

/// The memory of a load goes, whether the program then refits a mesh a frame, submits empty
/// frames or only polls; and refits make no buffer.
#[cfg(any(bloom_metal, bloom_d3d12))]
#[test]
fn the_memory_of_a_load_is_given_back() {
    let Some(rig) = Rig::new() else { return };
    let ground = rig.ground(65);
    let made = || rig.device.build_memory().0;
    let held = || rig.device.build_memory().1;
    let actor = [rig.blas(&ground, true)];
    let steady = rig.scene(&actor);
    for after in ["refits", "empty frames", "polls"] {
        for _ in 0..5 {
            let meshes: Vec<_> = (0..24).map(|_| rig.blas(&ground, false)).collect();
            let scene = rig.scene(&meshes);
            let mut encoder = rig.encoder();
            build(&mut encoder, &ground, &meshes, &scene);
            rig.queue.submit([encoder.finish()]);
        }
        let loading = held();
        assert!(loading > 32 << 20, "{after}: {loading} bytes while loading");
        rig.wait();
        let frames = UNUSED_FOR as u32 + 10;
        match after {
            "refits" => {
                let frame = || {
                    let mut encoder = rig.encoder();
                    build(&mut encoder, &ground, &actor, &steady);
                    rig.queue.submit([encoder.finish()]);
                };
                for _ in 0..frames {
                    frame();
                    rig.wait();
                }
                let before = made();
                for _ in 0..300 {
                    frame();
                    rig.wait();
                }
                assert_eq!(made(), before, "refits made buffers");
                // At most three frames in flight, as a program's: each works in three buffers at
                // most (the mesh's scratch, the instances, the scene's scratch).
                for i in 0..300 {
                    frame();
                    if i % 3 == 2 {
                        rig.wait();
                    }
                }
                let more = made() - before;
                assert!(more <= 9, "{more} buffers made by 300 frames of refits");
            }
            "empty frames" => rig.pass_time(frames),
            _ => (0..frames).for_each(|_| rig.poll()),
        }
        rig.wait();
        let then = held();
        assert!(then <= 8 << 20, "{after}: {then} of {loading} bytes stay");
        println!("build scratch, {after} after a load: {loading} bytes, then {then}");
    }
}

/// The GPU time of one call's builds by the scratch memory they stay within, the limits taken in
/// turn: `BGPU_LOAD_MESHES` (226) meshes of `BGPU_LOAD_SIDE` (48) vertices a side.
#[test]
#[ignore = "a measurement"]
fn measure_groups() {
    let Some(rig) = Rig::new() else { return };
    let from_env = |name: &str, or: usize| {
        let value = std::env::var(name).ok();
        value.and_then(|v| v.parse().ok()).unwrap_or(or)
    };
    let ground = rig.ground(from_env("BGPU_LOAD_SIDE", 48) as u32);
    let made = || -> Vec<_> {
        (0..from_env("BGPU_LOAD_MESHES", 226))
            .map(|_| rig.blas(&ground, false))
            .collect()
    };
    let mut meshes = made();
    let mut scene = rig.scene(&meshes);
    let queries = rig.device.create_query_set(&gpu::QuerySetDescriptor {
        label: None,
        ty: gpu::QueryType::Timestamp,
        count: 2,
    });
    let buffer = |usage| {
        rig.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("times"),
            size: 16,
            usage,
            mapped_at_creation: false,
        })
    };
    let limits = [32u64, 64, 128, 256, 1 << 20].map(|mib| mib << 20);
    let mut times = limits.map(|_| Vec::new());
    let mut waits = limits.map(|_| Vec::new());
    for round in 0..16 {
        for (at, limit) in limits.iter().enumerate() {
            let _limit = Limit::of(*limit);
            // As a load does, into structures nothing was built in yet.
            if from_env("BGPU_LOAD_FRESH", 1) == 1 {
                meshes = made();
                scene = rig.scene(&meshes);
            }
            let resolved = buffer(gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC);
            let read = buffer(gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST);
            let mut encoder = rig.encoder();
            encoder.build_acceleration_structures_timed(
                meshes.iter().map(|m| ground.entry(m)),
                &scene,
                Some(gpu::ComputePassTimestampWrites {
                    query_set: &queries,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            );
            encoder.resolve_query_set(&queries, 0..2, &resolved, 0);
            encoder.copy_buffer_to_buffer(&resolved, 0, &read, 0, 16);
            let start = std::time::Instant::now();
            rig.queue.submit([encoder.finish()]);
            read.slice(..)
                .map_async(gpu::MapMode::Read, |result| result.expect("mapped"));
            rig.wait();
            let waited = start.elapsed().as_secs_f64() * 1e3;
            let data = read.slice(..).get_mapped_range();
            let stamps: Vec<u64> = data
                .chunks_exact(8)
                .map(bytemuck::pod_read_unaligned)
                .collect();
            let ticks = stamps[1].saturating_sub(stamps[0]) as f64;
            // The first rounds make the buffers.
            if round > 1 {
                waits[at].push(waited);
                times[at].push(ticks * f64::from(rig.queue.get_timestamp_period()) / 1e6);
            }
        }
    }
    for ((limit, times), waits) in limits.iter().zip(&mut times).zip(&mut waits) {
        times.sort_by(f64::total_cmp);
        waits.sort_by(f64::total_cmp);
        println!(
            "groups: {} meshes of {} triangles within {} MiB: {:.2} ms on the GPU ({:.2} to {:.2}), \
             {:.2} ms waited",
            meshes.len(),
            ground.size.index_count.unwrap_or(0) / 3,
            limit >> 20,
            times[times.len() / 2],
            times[0],
            times[times.len() - 1],
            waits[waits.len() / 2],
        );
    }
}

/// A load of `BGPU_LOAD_FRAMES` (20) frames, each building `BGPU_LOAD_MESHES` (226) meshes of
/// `BGPU_LOAD_SIDE` (48) vertices a side within `BGPU_LOAD_LIMIT_MIB`, `BGPU_LOAD_FLIGHT` (3) frames in flight; then 300 frames that
/// refit one small mesh. Prints the memory the device has allocated past what is counted by kind:
/// the builds'. Alone in its process, on Metal: it counts the device's memory.
#[test]
#[ignore = "a measurement"]
fn measure_a_load() {
    let Some(rig) = Rig::new() else { return };
    let from_env = |name: &str, or: usize| {
        let value = std::env::var(name).ok();
        value.and_then(|v| v.parse().ok()).unwrap_or(or)
    };
    let frames = from_env("BGPU_LOAD_FRAMES", 20);
    let meshes = from_env("BGPU_LOAD_MESHES", 226);
    let ground = rig.ground(from_env("BGPU_LOAD_SIDE", 48) as u32);
    let small = rig.ground(48);
    let actor = [rig.blas(&small, true)];
    let steady = rig.scene(&actor);
    let uncounted = || {
        let report = rig.device.memory_report();
        report.device_allocated.unwrap_or(0) as i64 - report.total().unwrap_or(0) as i64
    };
    let mib = |bytes: i64| bytes as f64 / (1 << 20) as f64;
    rig.pass_time(3);
    let before = uncounted();
    let (mut peak, mut cpu) = (0, std::time::Duration::ZERO);
    let start = std::time::Instant::now();
    let _limit = std::env::var("BGPU_LOAD_LIMIT_MIB")
        .ok()
        .and_then(|mib| Some(Limit::of(mib.parse::<u64>().ok()? << 20)));
    let mut loaded = Vec::new();
    let mut flying = std::collections::VecDeque::new();
    for _ in 0..frames {
        let made: Vec<_> = (0..meshes).map(|_| rig.blas(&ground, false)).collect();
        let scene = rig.scene(&made);
        let recording = std::time::Instant::now();
        let mut encoder = rig.encoder();
        encoder.build_acceleration_structures(made.iter().map(|m| ground.entry(m)), &scene);
        cpu += recording.elapsed();
        flying.push_back(rig.queue.submit([encoder.finish()]));
        peak = peak.max(uncounted() - before);
        if flying.len() == from_env("BGPU_LOAD_FLIGHT", 3) {
            let _ = rig.device.poll(gpu::PollType::Wait {
                submission_index: flying.pop_front(),
                timeout: None,
            });
        }
        loaded.push((made, scene));
    }
    rig.wait();
    let load = start.elapsed();
    let after = uncounted() - before;
    let mut at = Vec::new();
    for frame in 1..=300 {
        let mut encoder = rig.encoder();
        encoder.build_acceleration_structures([small.entry(&actor[0])], &steady);
        rig.queue.submit([encoder.finish()]);
        rig.wait();
        if [1, 60, 130, 300].contains(&frame) {
            at.push(format!("{:.0}", mib(uncounted() - before)));
        }
    }
    println!(
        "load: {frames} frames of {meshes} meshes of {} triangles: peak {:.0} MiB, after {:.0}, \
         after 1/60/130/300 refits {}; {:.1} ms in all, recording {:.2} ms a frame",
        ground.size.index_count.unwrap_or(0) / 3,
        mib(peak),
        mib(after),
        at.join("/"),
        load.as_secs_f64() * 1e3,
        cpu.as_secs_f64() * 1e3 / frames as f64,
    );
}
