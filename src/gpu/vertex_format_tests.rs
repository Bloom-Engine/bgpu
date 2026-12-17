//! Every vertex format of the WebGPU specification on the build's backend: each feeds a draw whose
//! fragment writes what the vertex shader read into a float texture, and the texel is compared with
//! the bytes' meaning. So a format a backend lacks, or takes for another, fails here and not in a
//! program. Components a format lacks read as 0, 0, 0, 1.
//!
//! Without an adapter the drawing test says so on a "skip:" line and proves nothing.

use super::vocab::WEBGPU_VERTEX_FORMATS;
use crate::gpu::{self, VertexFormat};

/// The type a shader reads the format as.
#[derive(Clone, Copy, PartialEq)]
enum Read {
    Float,
    Uint,
    Sint,
}

/// A format's bytes, and what a shader gets from them.
struct Case {
    read: Read,
    bytes: Vec<u8>,
    value: [f32; 4],
}

fn bytes<const N: usize, const B: usize>(values: &[[u8; B]; N], count: usize) -> Vec<u8> {
    values[..count].concat()
}

fn first(values: [f32; 4], count: usize) -> [f32; 4] {
    let mut out = [0.0, 0.0, 0.0, 1.0];
    out[..count].copy_from_slice(&values[..count]);
    out
}

/// `None` for the 64-bit floats, which WebGPU does not have.
fn case(format: VertexFormat) -> Option<Case> {
    use VertexFormat as V;
    const U8: [u8; 4] = [7, 200, 33, 255];
    const I8: [i8; 4] = [-7, 100, -33, 127];
    const U16: [u16; 4] = [7, 40_000, 333, 65_535];
    const I16: [i16; 4] = [-7, 30_000, -333, 32_767];
    const U32: [u32; 4] = [7, 70_000, 333, 1 << 24];
    const I32: [i32; 4] = [-7, 70_000, -333, 1 << 24];
    const F32: [f32; 4] = [0.5, -2.0, 1000.25, 0.125];
    let u8s = |count| bytes(&U8.map(u8::to_le_bytes), count);
    let i8s = |count| bytes(&I8.map(i8::to_le_bytes), count);
    let u16s = |count| bytes(&U16.map(u16::to_le_bytes), count);
    let i16s = |count| bytes(&I16.map(i16::to_le_bytes), count);
    // 0.5, -2, 1, 0.25 as 16-bit floats
    let halves = |count| {
        bytes(
            &[0x3800u16, 0xC000, 0x3C00, 0x3400].map(u16::to_le_bytes),
            count,
        )
    };
    let f32s = |count| bytes(&F32.map(f32::to_le_bytes), count);
    let u32s = |count| bytes(&U32.map(u32::to_le_bytes), count);
    let i32s = |count| bytes(&I32.map(i32::to_le_bytes), count);
    let over = |values: [f32; 4], by: f32| values.map(|value| value / by);
    let (u8f, i8f) = (U8.map(f32::from), I8.map(f32::from));
    let (u16f, i16f) = (U16.map(f32::from), I16.map(f32::from));
    let (u32f, i32f) = (U32.map(|v| v as f32), I32.map(|v| v as f32));
    let half = [0.5, -2.0, 1.0, 0.25];
    let (read, bytes, value) = match format {
        V::Uint8 => (Read::Uint, u8s(1), first(u8f, 1)),
        V::Uint8x2 => (Read::Uint, u8s(2), first(u8f, 2)),
        V::Uint8x4 => (Read::Uint, u8s(4), u8f),
        V::Sint8 => (Read::Sint, i8s(1), first(i8f, 1)),
        V::Sint8x2 => (Read::Sint, i8s(2), first(i8f, 2)),
        V::Sint8x4 => (Read::Sint, i8s(4), i8f),
        V::Unorm8 => (Read::Float, u8s(1), first(over(u8f, 255.0), 1)),
        V::Unorm8x2 => (Read::Float, u8s(2), first(over(u8f, 255.0), 2)),
        V::Unorm8x4 => (Read::Float, u8s(4), over(u8f, 255.0)),
        V::Snorm8 => (Read::Float, i8s(1), first(over(i8f, 127.0), 1)),
        V::Snorm8x2 => (Read::Float, i8s(2), first(over(i8f, 127.0), 2)),
        V::Snorm8x4 => (Read::Float, i8s(4), over(i8f, 127.0)),
        V::Uint16 => (Read::Uint, u16s(1), first(u16f, 1)),
        V::Uint16x2 => (Read::Uint, u16s(2), first(u16f, 2)),
        V::Uint16x4 => (Read::Uint, u16s(4), u16f),
        V::Sint16 => (Read::Sint, i16s(1), first(i16f, 1)),
        V::Sint16x2 => (Read::Sint, i16s(2), first(i16f, 2)),
        V::Sint16x4 => (Read::Sint, i16s(4), i16f),
        V::Unorm16 => (Read::Float, u16s(1), first(over(u16f, 65_535.0), 1)),
        V::Unorm16x2 => (Read::Float, u16s(2), first(over(u16f, 65_535.0), 2)),
        V::Unorm16x4 => (Read::Float, u16s(4), over(u16f, 65_535.0)),
        V::Snorm16 => (Read::Float, i16s(1), first(over(i16f, 32_767.0), 1)),
        V::Snorm16x2 => (Read::Float, i16s(2), first(over(i16f, 32_767.0), 2)),
        V::Snorm16x4 => (Read::Float, i16s(4), over(i16f, 32_767.0)),
        V::Float16 => (Read::Float, halves(1), first(half, 1)),
        V::Float16x2 => (Read::Float, halves(2), first(half, 2)),
        V::Float16x4 => (Read::Float, halves(4), half),
        V::Float32 => (Read::Float, f32s(1), first(F32, 1)),
        V::Float32x2 => (Read::Float, f32s(2), first(F32, 2)),
        V::Float32x3 => (Read::Float, f32s(3), first(F32, 3)),
        V::Float32x4 => (Read::Float, f32s(4), F32),
        V::Uint32 => (Read::Uint, u32s(1), first(u32f, 1)),
        V::Uint32x2 => (Read::Uint, u32s(2), first(u32f, 2)),
        V::Uint32x3 => (Read::Uint, u32s(3), first(u32f, 3)),
        V::Uint32x4 => (Read::Uint, u32s(4), u32f),
        V::Sint32 => (Read::Sint, i32s(1), first(i32f, 1)),
        V::Sint32x2 => (Read::Sint, i32s(2), first(i32f, 2)),
        V::Sint32x3 => (Read::Sint, i32s(3), first(i32f, 3)),
        V::Sint32x4 => (Read::Sint, i32s(4), i32f),
        V::Unorm10_10_10_2 => {
            let word = 100u32 | (600 << 10) | (1023 << 20) | (2 << 30);
            let value = [100.0 / 1023.0, 600.0 / 1023.0, 1.0, 2.0 / 3.0];
            (Read::Float, word.to_le_bytes().to_vec(), value)
        }
        V::Unorm8x4Bgra => {
            let [b, g, r, a] = over(u8f, 255.0);
            (Read::Float, u8s(4), [r, g, b, a])
        }
        V::Float64 | V::Float64x2 | V::Float64x3 | V::Float64x4 => return None,
    };
    Some(Case { read, bytes, value })
}

#[test]
fn the_cases_are_the_formats_of_the_specification() {
    for (at, format) in WEBGPU_VERTEX_FORMATS.iter().enumerate() {
        assert!(!WEBGPU_VERTEX_FORMATS[..at].contains(format), "{format:?}");
        let case = self::case(*format).unwrap_or_else(|| panic!("no case for {format:?}"));
        assert_eq!(case.bytes.len() as u64, format.size(), "{format:?}");
    }
}

/// The browser's backend names a format by its place in this list, so the JavaScript's must have the
/// same order.
#[test]
fn the_javascript_names_the_same_formats_in_the_same_order() {
    let source = include_str!("webgpu/js/bloom_gpu.js");
    let list = source.split("vertexFormat: [").nth(1).expect("the list");
    let list = list.split(']').next().expect("its end");
    let theirs: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
    let ours: Vec<String> = WEBGPU_VERTEX_FORMATS
        .iter()
        .map(|format| match format {
            VertexFormat::Unorm10_10_10_2 => "unorm10-10-10-2".to_string(),
            VertexFormat::Unorm8x4Bgra => "unorm8x4-bgra".to_string(),
            other => format!("{other:?}").to_lowercase(),
        })
        .collect();
    assert_eq!(theirs, ours);
}

const TARGET: gpu::TextureFormat = gpu::TextureFormat::Rgba32Float;
const WIDTH: u32 = 64;

/// A pipeline that fills its viewport with the attribute, read as the case says.
fn pipeline(device: &gpu::Device, format: VertexFormat, case: &Case) -> gpu::RenderPipeline {
    let read = match case.read {
        Read::Float => "vec4<f32>",
        Read::Uint => "vec4<u32>",
        Read::Sint => "vec4<i32>",
    };
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("vertex format"),
        source: gpu::ShaderSource::Wgsl(
            format!(
                "
struct Out {{ @builtin(position) at: vec4<f32>, @location(0) @interpolate(flat) value: vec4<f32> }}
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) value: {read}) -> Out {{
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return Out(vec4<f32>(corners[i], 0.0, 1.0), vec4<f32>(value));
}}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> {{ return in.value; }}
"
            )
            .into(),
        ),
    });
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("vertex format"),
        layout: None,
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[gpu::VertexBufferLayout {
                array_stride: format.size().next_multiple_of(4),
                step_mode: gpu::VertexStepMode::Vertex,
                attributes: &[gpu::VertexAttribute {
                    format,
                    offset: 0,
                    shader_location: 0,
                }],
            }],
        },
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(TARGET.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[test]
fn every_format_gives_a_shader_what_its_bytes_mean() {
    use gpu::util::DeviceExt;
    let Some((device, queue)) = super::resolve_tests::device() else {
        return;
    };
    let target = device.create_texture(&gpu::TextureDescriptor {
        label: Some("vertex formats"),
        size: gpu::Extent3d {
            width: WIDTH,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: TARGET,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let draws: Vec<_> = WEBGPU_VERTEX_FORMATS
        .iter()
        .map(|&format| {
            let case = self::case(format).expect("a case");
            let mut vertex = case.bytes.clone();
            vertex.resize(vertex.len().next_multiple_of(4), 0);
            let buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("vertex format"),
                contents: &vertex.repeat(3),
                usage: gpu::BufferUsages::VERTEX,
            });
            let pipeline = pipeline(&device, format, &case);
            (format, case, buffer, pipeline)
        })
        .collect();
    assert!(draws.len() <= WIDTH as usize);

    let view = target.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    {
        let color = [Some(gpu::ColorTarget::new(
            &view,
            gpu::LoadOp::Clear(gpu::Color::BLACK),
            gpu::StoreOp::Store,
        ))];
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: None,
            color: &color,
            depth: None,
            timestamps: None,
        });
        for (at, (_, _, buffer, pipeline)) in draws.iter().enumerate() {
            pass.set_viewport(at as f32, 0.0, 1.0, 1.0, 0.0, 1.0);
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..3, 0..1);
        }
    }
    let row = WIDTH * 16;
    assert_eq!(row % gpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("vertex formats"),
        size: u64::from(row),
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(1),
            },
        },
        gpu::Extent3d {
            width: WIDTH,
            height: 1,
            depth_or_array_layers: 1,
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
    let read = readback.slice(..).get_mapped_range().to_vec();

    let mut wrong = Vec::new();
    for (at, (format, case, _, _)) in draws.iter().enumerate() {
        let texel: [f32; 4] = std::array::from_fn(|lane| {
            let from = at * 16 + lane * 4;
            f32::from_le_bytes(read[from..from + 4].try_into().expect("four bytes"))
        });
        let near = |(got, want): (&f32, &f32)| (got - want).abs() <= want.abs() * 1.0e-6 + 1.0e-6;
        if !texel.iter().zip(&case.value).all(near) {
            wrong.push(format!("{format:?}: {texel:?}, and not {:?}", case.value));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    eprintln!("vertex formats: {} drawn", draws.len());
}
