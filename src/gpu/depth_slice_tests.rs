//! A pass that draws into one slice of a 3D texture (`ColorTarget::depth_slice`, WebGPU's
//! `depthSlice`), on the build's backend, through the facade only. A 4x4x4 texture: a slice is
//! cleared and another drawn into, two slices are drawn into in one pass, a slice of the second
//! mip is drawn into, and an integer slice is cleared to a value a float cannot carry. Each time
//! every slice is read back: the slices not named hold what they held, zero at first. Then, with
//! `Validation::Full`, the four things WebGPU refuses are refused.
//!
//! Without an adapter it says so on a "skip:" line and proves nothing; on a macOS CI runner that is
//! a failure, as in `clear_tests.rs`.

use super::resolve_tests::device;
use crate::gpu;

const SIZE: u32 = 4;
const FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;

/// All of the target: green at location 0, white at location 1.
const SHADER: &str = "
struct Out {
    @location(0) first: vec4<f32>,
    @location(1) second: vec4<f32>,
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4<f32>(corners[i], 0.0, 1.0);
}
@fragment fn one() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
@fragment fn two() -> Out {
    return Out(vec4<f32>(0.0, 1.0, 0.0, 1.0), vec4<f32>(1.0, 1.0, 1.0, 1.0));
}
";

const ZERO: [u8; 4] = [0; 4];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const WHITE: [u8; 4] = [255; 4];

fn volume(device: &gpu::Device, format: gpu::TextureFormat, mips: u32) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some("depth slice"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: SIZE,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: gpu::TextureDimension::D3,
        format,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// A view of one mip, as a pass takes it.
fn mip(texture: &gpu::Texture, mip: u32) -> gpu::TextureView {
    texture.create_view(&gpu::TextureViewDescriptor {
        base_mip_level: mip,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

/// Draws all of `targets` green (and white, with two of them).
fn pipeline(device: &gpu::Device, targets: usize) -> gpu::RenderPipeline {
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("depth slice"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let formats = [Some(FORMAT.into()), Some(FORMAT.into())];
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("depth slice"),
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
            entry_point: Some(["one", "two"][targets - 1]),
            compilation_options: Default::default(),
            targets: &formats[..targets],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Submits `encoder` with a copy of mip `level` of `texture` after it, and reads it back: the
/// four bytes of each texel, a slice after another, a row after another.
fn read(
    device: &gpu::Device,
    queue: &gpu::Queue,
    mut encoder: gpu::CommandEncoder,
    texture: &gpu::Texture,
    level: u32,
) -> Vec<Vec<[u8; 4]>> {
    let size = SIZE >> level;
    let row = (size * 4).next_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("depth slice readback"),
        size: (row * size * size) as u64,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(size),
            },
        },
        gpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
    );
    queue.submit(Some(encoder.finish()));
    let (send, receive) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(gpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receive.recv().expect("the callback").expect("mapped");
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    let texel = |z: u32, y: u32, x: u32| {
        let at = ((z * size + y) * row + x * 4) as usize;
        [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
    };
    let slice = |z| (0..size * size).map(move |i| texel(z, i / size, i % size));
    (0..size).map(|z| slice(z).collect()).collect()
}

/// Every texel of slice `z` is `texel`.
#[track_caller]
fn holds(slices: &[Vec<[u8; 4]>], z: usize, texel: [u8; 4], what: &str) {
    for (at, here) in slices[z].iter().enumerate() {
        assert_eq!(*here, texel, "{what}: slice {z}, texel {at}");
    }
}

fn encoder(device: &gpu::Device) -> gpu::CommandEncoder {
    device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("depth slice"),
    })
}

fn clear(color: gpu::Color) -> gpu::LoadOp<gpu::Color> {
    gpu::LoadOp::Clear(color)
}

#[test]
fn a_pass_draws_into_one_slice_of_a_3d_texture() {
    let Some((device, queue)) = device() else {
        return;
    };
    let texture = volume(&device, FORMAT, 1);
    let view = mip(&texture, 0);
    let pipeline = pipeline(&device, 1);

    // Slice 2 of a texture nothing has written, cleared: the others stay zero.
    let mut commands = encoder(&device);
    drop(
        commands.begin_render(&gpu::RenderTargets {
            label: Some("clears slice 2"),
            color: &[Some(
                gpu::ColorTarget::new(&view, clear(gpu::Color::RED), gpu::StoreOp::Store)
                    .with_depth_slice(2),
            )],
            depth: None,
            timestamps: None,
        }),
    );
    let slices = read(&device, &queue, commands, &texture, 0);
    for (z, texel) in [ZERO, ZERO, RED, ZERO].into_iter().enumerate() {
        holds(&slices, z, texel, "after the clear of slice 2");
    }

    // Slice 1 loaded and drawn into: slice 2 keeps its red.
    let mut commands = encoder(&device);
    {
        let color = [Some(
            gpu::ColorTarget::new(&view, gpu::LoadOp::Load, gpu::StoreOp::Store)
                .with_depth_slice(1),
        )];
        let mut pass = commands.begin_render(&gpu::RenderTargets {
            label: Some("draws into slice 1"),
            color: &color,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    let slices = read(&device, &queue, commands, &texture, 0);
    for (z, texel) in [ZERO, GREEN, RED, ZERO].into_iter().enumerate() {
        holds(&slices, z, texel, "after the draw into slice 1");
    }
    eprintln!("depth slice: ok");
}

#[test]
fn a_pass_draws_into_two_slices_of_a_3d_texture() {
    let Some((device, queue)) = device() else {
        return;
    };
    let texture = volume(&device, FORMAT, 1);
    let view = mip(&texture, 0);
    let pipeline = pipeline(&device, 2);
    let mut commands = encoder(&device);
    {
        let target = |slice| {
            gpu::ColorTarget::new(&view, clear(gpu::Color::RED), gpu::StoreOp::Store)
                .with_depth_slice(slice)
        };
        let color = [Some(target(0)), Some(target(3))];
        let mut pass = commands.begin_render(&gpu::RenderTargets {
            label: Some("draws into slices 0 and 3"),
            color: &color,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    let slices = read(&device, &queue, commands, &texture, 0);
    for (z, texel) in [GREEN, ZERO, ZERO, WHITE].into_iter().enumerate() {
        holds(&slices, z, texel, "two slices in a pass");
    }
    eprintln!("depth slice: two in a pass: ok");
}

#[test]
fn a_pass_draws_into_a_slice_of_a_mip_of_a_3d_texture() {
    let Some((device, queue)) = device() else {
        return;
    };
    let texture = volume(&device, FORMAT, 2);
    let view = mip(&texture, 1);
    let pipeline = pipeline(&device, 1);
    let mut commands = encoder(&device);
    {
        // The second mip is 2x2x2: slice 1 is its last.
        let color = [Some(
            gpu::ColorTarget::new(&view, clear(gpu::Color::RED), gpu::StoreOp::Store)
                .with_depth_slice(1),
        )];
        let mut pass = commands.begin_render(&gpu::RenderTargets {
            label: Some("draws into slice 1 of mip 1"),
            color: &color,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    let slices = read(&device, &queue, commands, &texture, 1);
    for (z, texel) in [ZERO, GREEN].into_iter().enumerate() {
        holds(&slices, z, texel, "mip 1");
    }
    let slices = read(&device, &queue, encoder(&device), &texture, 0);
    for z in 0..SIZE as usize {
        holds(&slices, z, ZERO, "mip 0, which no pass named");
    }
    eprintln!("depth slice: a mip: ok");
}

/// As `clear_tests.rs`: 16777217 is not a float, so Direct3D 12 clears it another way, which
/// must clear the one slice too.
#[test]
fn an_integer_clear_of_a_slice_leaves_the_other_slices() {
    let Some((device, queue)) = device() else {
        return;
    };
    let texture = volume(&device, gpu::TextureFormat::R32Uint, 1);
    let view = mip(&texture, 0);
    let (first, second) = (16_777_217u32, 0xFFFF_FFFEu32);
    let mut commands = encoder(&device);
    for (slice, value) in [(1, first), (2, second)] {
        let value = gpu::Color {
            r: value as f64,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        };
        drop(
            commands.begin_render(&gpu::RenderTargets {
                label: Some("clears an integer slice"),
                color: &[Some(
                    gpu::ColorTarget::new(&view, clear(value), gpu::StoreOp::Store)
                        .with_depth_slice(slice),
                )],
                depth: None,
                timestamps: None,
            }),
        );
    }
    let slices = read(&device, &queue, commands, &texture, 0);
    for (z, value) in [0, first, second, 0].into_iter().enumerate() {
        holds(&slices, z, value.to_le_bytes(), "integer clears");
    }
    eprintln!("depth slice: integer clear: ok");
}

// Not through an external backend: `gpu::Validation` is the backend's own there.
#[cfg(not(bloom_external))]
#[test]
fn full_validation_refuses_what_webgpu_refuses_of_a_depth_slice() {
    let Some((device, queue)) = device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);
    let texture = volume(&device, FORMAT, 2);
    let (whole, half) = (mip(&texture, 0), mip(&texture, 1));
    let flat = super::resolve_tests::target(&device, 1, gpu::TextureUsages::RENDER_ATTACHMENT);
    let flat = flat.create_view(&Default::default());
    let target = |view, slice: Option<u32>| {
        let target = gpu::ColorTarget::new(view, clear(gpu::Color::RED), gpu::StoreOp::Store);
        Some(match slice {
            Some(slice) => target.with_depth_slice(slice),
            None => target,
        })
    };
    let cases: [(&[_], &str); 5] = [
        (&[target(&flat, Some(0))], "not of dimension 3D"),
        (&[target(&whole, None)], "names no depth slice"),
        (&[target(&whole, Some(SIZE))], "the texture is 4 deep"),
        // Slice 2 is there at mip 0, and not at mip 1.
        (&[target(&half, Some(2))], "the texture is 2 deep"),
        (
            &[target(&whole, Some(1)), target(&whole, Some(1))],
            "that an earlier target of the pass names too",
        ),
    ];
    for (color, why) in cases {
        let mut commands = encoder(&device);
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        drop(commands.begin_render(&gpu::RenderTargets {
            label: Some("refused"),
            color,
            depth: None,
            timestamps: None,
        }));
        let error = pollster::block_on(scope.pop()).unwrap_or_else(|| panic!("no error: {why}"));
        let error = error.to_string();
        assert!(error.contains("render pass `refused`"), "{error}");
        assert!(error.contains(why), "{error}");
        // Submitted: refused, nothing goes.
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        queue.submit([commands.finish()]);
        let error = pollster::block_on(scope.pop()).expect("an error at submit");
        let error = error.to_string();
        assert!(error.contains("a command buffer is invalid"), "{error}");
    }
    // What is allowed stays allowed: two slices of a mip, and a slice of each mip, in one pass.
    let mut commands = encoder(&device);
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    drop(commands.begin_render(&gpu::RenderTargets {
        label: Some("allowed"),
        color: &[target(&whole, Some(1)), target(&whole, Some(2))],
        depth: None,
        timestamps: None,
    }));
    queue.submit([commands.finish()]);
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("two slices of a mip in one pass: {error}");
    }
    let slices = read(&device, &queue, encoder(&device), &texture, 0);
    for (z, texel) in [ZERO, RED, RED, ZERO].into_iter().enumerate() {
        holds(&slices, z, texel, "after the refusals");
    }
    eprintln!("depth slice: refused: ok");
}
