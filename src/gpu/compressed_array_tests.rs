//! A 2D array of block-compressed layers with every mip, on the build's backend, through the facade
//! only: three layers of 16x8 down to 1x1, so the last mips are smaller than a block. Each block is
//! one colour that says its layer, its mip and its place, written by hand so that it decodes exactly.
//! The texture is filled in each of the three ways a program has: `create_texture_with_data`, a
//! `write_texture` for each layer of each mip, and one for all the layers of a mip. Then a compute
//! pass loads and samples every texel of every layer and mip, and each must be its block's colour;
//! of an sRGB format, its linear value.
//!
//! One test for BC7 and one for ASTC 4x4. An adapter that does not offer the family says "NOT RUN"
//! and nothing else: that line is no pass, and `ci/kit.sh` asks for the "ok" where the family must be.

use crate::gpu;
use gpu::util::{DeviceExt, TextureDataOrder};

const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;
const LAYERS: u32 = 3;
const MIPS: u32 = 5;
/// The side of a block, and its bytes, in both families.
const BLOCK: u32 = 4;
const BLOCK_BYTES: u32 = 16;

/// Texel `i` is at `x, y` of a layer and a mip: what a load gives, and what a nearest sample at its
/// centre gives.
const SHADER: &str = "
@group(0) @binding(0) var layers: texture_2d_array<f32>;
@group(0) @binding(1) var nearest: sampler;
@group(0) @binding(2) var<storage, read> texels: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> found: array<vec4<f32>>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = texels[id.x];
    let size = vec2<f32>(textureDimensions(layers, t.w));
    let uv = (vec2<f32>(t.xy) + 0.5) / size;
    found[id.x * 2u] = textureLoad(layers, t.xy, t.z, t.w);
    found[id.x * 2u + 1u] = textureSampleLevel(layers, nearest, uv, t.z, f32(t.w));
}
";

/// The colour of a block. Every channel is odd, which BC7's mode 6 holds exactly.
fn color(layer: u32, mip: u32, column: u32, row: u32) -> [u8; 4] {
    [
        (15 + layer * 80) as u8,
        (15 + mip * 48) as u8,
        (15 + column * 60) as u8,
        (55 + row * 100) as u8,
    ]
}

/// A BC7 block of one colour: mode 6, both endpoints the colour, every index 0.
fn bc7(color: [u8; 4]) -> [u8; 16] {
    let mut block = 1u128 << 6;
    for (channel, value) in color.into_iter().enumerate() {
        assert!(value % 2 == 1, "{value} needs a low bit of 0");
        let seven = u128::from(value >> 1);
        block |= (seven | seven << 7) << (7 + channel * 14);
    }
    // The low bit of each endpoint's channels.
    block |= 0b11 << 63;
    block.to_le_bytes()
}

/// An ASTC block of one colour, whatever its footprint: a void extent, sixteen bits a channel.
fn astc(color: [u8; 4]) -> [u8; 16] {
    let mut block = [0xFF; 16];
    (block[0], block[1]) = (0xFC, 0xFD);
    for (channel, value) in color.into_iter().enumerate() {
        block[8 + channel * 2..10 + channel * 2].copy_from_slice(&[value; 2]);
    }
    block
}

/// The texels of a mip, and its blocks.
fn mip_size(mip: u32) -> ([u32; 2], [u32; 2]) {
    let texels = [(WIDTH >> mip).max(1), (HEIGHT >> mip).max(1)];
    (texels, texels.map(|side| side.div_ceil(BLOCK)))
}

/// The blocks of one layer of one mip.
fn blocks(layer: u32, mip: u32, encode: fn([u8; 4]) -> [u8; 16]) -> Vec<u8> {
    let (_, [columns, rows]) = mip_size(mip);
    (0..rows)
        .flat_map(|row| (0..columns).map(move |column| (column, row)))
        .flat_map(|(column, row)| encode(color(layer, mip, column, row)))
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Fill {
    WithData,
    EachLayer,
    AllLayers,
}

/// The array of `format`, filled as `fill` says.
fn array(
    device: &gpu::Device,
    queue: &gpu::Queue,
    format: gpu::TextureFormat,
    encode: fn([u8; 4]) -> [u8; 16],
    fill: Fill,
) -> gpu::Texture {
    let desc = gpu::TextureDescriptor {
        label: Some("compressed array"),
        size: gpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: LAYERS,
        },
        mip_level_count: MIPS,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
        view_formats: &[],
    };
    if let Fill::WithData = fill {
        let data: Vec<u8> = (0..LAYERS)
            .flat_map(|layer| (0..MIPS).flat_map(move |mip| blocks(layer, mip, encode)))
            .collect();
        return device.create_texture_with_data(queue, &desc, TextureDataOrder::LayerMajor, &data);
    }
    let texture = device.create_texture(&desc);
    for mip in 0..MIPS {
        let (_, [columns, rows]) = mip_size(mip);
        let write = |first: u32, count: u32, data: &[u8]| {
            queue.write_texture(
                gpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: gpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: first,
                    },
                    aspect: gpu::TextureAspect::All,
                },
                data,
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(columns * BLOCK_BYTES),
                    rows_per_image: Some(rows),
                },
                // Whole blocks, as WebGPU asks: past the edge of a mip smaller than one.
                gpu::Extent3d {
                    width: columns * BLOCK,
                    height: rows * BLOCK,
                    depth_or_array_layers: count,
                },
            );
        };
        match fill {
            Fill::AllLayers => {
                let data: Vec<u8> = (0..LAYERS)
                    .flat_map(|layer| blocks(layer, mip, encode))
                    .collect();
                write(0, LAYERS, &data);
            }
            // The last layer first: the order must not matter.
            _ => (0..LAYERS)
                .rev()
                .for_each(|layer| write(layer, 1, &blocks(layer, mip, encode))),
        }
    }
    texture
}

/// Every texel of every layer and mip: `x, y, layer, mip`.
fn texels() -> Vec<[u32; 4]> {
    let mut all = Vec::new();
    for layer in 0..LAYERS {
        for mip in 0..MIPS {
            let ([width, height], _) = mip_size(mip);
            for y in 0..height {
                all.extend((0..width).map(|x| [x, y, layer, mip]));
            }
        }
    }
    all
}

/// What a load and a sample of each of `texels` give.
fn found(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pipeline: &gpu::ComputePipeline,
    texture: &gpu::Texture,
    texels: &[[u32; 4]],
) -> Vec<[[f32; 4]; 2]> {
    let view = texture.create_view(&gpu::TextureViewDescriptor {
        dimension: Some(gpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    // Nearest in every direction, mips too: the default.
    let nearest = device.create_sampler(&gpu::SamplerDescriptor::default());
    let asked = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("compressed array texels"),
        contents: bytemuck::cast_slice(texels),
        usage: gpu::BufferUsages::STORAGE,
    });
    let size = (texels.len() * std::mem::size_of::<[[f32; 4]; 2]>()) as u64;
    let buffer = |label, usage| {
        device.create_buffer(&gpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(
        "compressed array found",
        gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
    );
    let readback = buffer(
        "compressed array readback",
        gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
    );
    let group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("compressed array"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(&view),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: gpu::BindingResource::Sampler(&nearest),
            },
            gpu::BindGroupEntry {
                binding: 2,
                resource: asked.as_entire_binding(),
            },
            gpu::BindGroupEntry {
                binding: 3,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("compressed array"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("compressed array"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(texels.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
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
    bytes
        .chunks_exact(16)
        .map(|texel| {
            let channel = |at: usize| {
                f32::from_le_bytes([texel[at], texel[at + 1], texel[at + 2], texel[at + 3]])
            };
            [channel(0), channel(4), channel(8), channel(12)]
        })
        .collect::<Vec<_>>()
        .chunks_exact(2)
        .map(|pair| [pair[0], pair[1]])
        .collect()
}

/// What a texture of the colour gives a shader.
fn expected(color: [u8; 4], srgb: bool) -> [f32; 4] {
    let mut out = color.map(|value| f32::from(value) / 255.0);
    if srgb {
        for value in &mut out[..3] {
            *value = match *value <= 0.04045 {
                true => *value / 12.92,
                false => ((*value + 0.055) / 1.055).powf(2.4),
            };
        }
    }
    out
}

/// A device with `feature`, and its adapter's name; `None` when there is none to test.
fn device(family: &str, feature: gpu::Features) -> Option<(gpu::Device, gpu::Queue, String)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let options = gpu::RequestAdapterOptions::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
        // A macOS CI runner always has a GPU (Metal), so none there is a failure.
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "compressed arrays: no adapter on a macOS CI runner"
        );
        crate::test_device::proved_nothing("compressed arrays: no adapter");
        return None;
    };
    let info = adapter.get_info();
    let name = format!("{} ({:?})", info.name, info.backend);
    if !adapter.features().contains(feature) {
        eprintln!("compressed arrays: {family}: NOT RUN, {name} does not offer it");
        return None;
    }
    let desc = gpu::DeviceDescriptor {
        required_features: feature,
        ..Default::default()
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&desc)).expect("compressed arrays: a device");
    Some((device, queue, name))
}

/// Both formats of a family, filled in all three ways.
fn check(
    family: &str,
    feature: gpu::Features,
    formats: [(gpu::TextureFormat, bool); 2],
    encode: fn([u8; 4]) -> [u8; 16],
) {
    let Some((device, queue, name)) = self::device(family, feature) else {
        return;
    };
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("compressed array"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("compressed array"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let texels = self::texels();
    for (format, srgb) in formats {
        for fill in [Fill::WithData, Fill::EachLayer, Fill::AllLayers] {
            let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
            let texture = array(&device, &queue, format, encode, fill);
            let found = self::found(&device, &queue, &pipeline, &texture, &texels);
            let error = pollster::block_on(scope.pop()).map(|error| error.to_string());
            assert_eq!(error, None, "{format:?} {fill:?}");
            assert_eq!(found.len(), texels.len());
            for (&[x, y, layer, mip], found) in texels.iter().zip(&found) {
                let want = expected(color(layer, mip, x / BLOCK, y / BLOCK), srgb);
                for (how, found) in ["load", "sample"].into_iter().zip(found) {
                    // Half a step of eight bits; the colours of two blocks are further apart.
                    let close = want.iter().zip(found).all(|(a, b)| (a - b).abs() < 0.002);
                    assert!(
                        close,
                        "{format:?} {fill:?}, {how} of texel {x},{y} of layer {layer}, mip {mip}: \
                         {found:?}, not {want:?}"
                    );
                }
            }
        }
    }
    eprintln!(
        "compressed arrays: {family}: {} texels of {LAYERS} layers and {MIPS} mips on {name}",
        texels.len()
    );
    eprintln!("compressed arrays: {family}: ok");
}

#[test]
fn a_bc7_array_holds_every_layer_and_mip() {
    check(
        "bc7",
        gpu::Features::TEXTURE_COMPRESSION_BC,
        [
            (gpu::TextureFormat::Bc7RgbaUnorm, false),
            (gpu::TextureFormat::Bc7RgbaUnormSrgb, true),
        ],
        bc7,
    );
}

#[test]
fn an_astc_array_holds_every_layer_and_mip() {
    let format = |channel| gpu::TextureFormat::Astc {
        block: gpu::AstcBlock::B4x4,
        channel,
    };
    check(
        "astc 4x4",
        gpu::Features::TEXTURE_COMPRESSION_ASTC,
        [
            (format(gpu::AstcChannel::Unorm), false),
            (format(gpu::AstcChannel::UnormSrgb), true),
        ],
        astc,
    );
}
