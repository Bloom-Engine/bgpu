//! A bind group outlives the texture handle and the view it was made with, as WebGPU says: the
//! group keeps what it shows. An array texture is written, a bind group shows a view of all its
//! layers, and both handles are dropped; then new targets are made, which may come where the freed
//! texture's state was, and the group is drawn with into each. The check that a pass does not read
//! what it draws to (`usage_check.rs`) must not take a new target for the dropped texture, as it
//! did when it named textures by address. Each target is read back: it holds the layer the shader
//! loads, so the texture the group shows was still there.
//!
//! Twice: with `Validation::Full`, where a refusal is a validation error, so the comparison is made
//! in a release build too; and with the device's default, where in a debug build (or with
//! `Diagnostics::checks`) a refusal is a panic.

use super::resolve_tests::{device, read, target};
use crate::gpu;

const SIZE: u32 = 64;
const LAYERS: u32 = 4;
/// The layer the shader loads, and its colour.
const LAYER: u32 = 2;
const COLOUR: [u8; 4] = [40, 200, 90, 255];
/// New targets after the drop: each may land where the freed texture's state was.
const TARGETS: usize = 16;

const SHADER: &str = "
@group(0) @binding(0) var layers: texture_2d_array<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var x = array<f32, 3>(-1.0, 3.0, -1.0);
    var y = array<f32, 3>(-1.0, -1.0, 3.0);
    return vec4<f32>(x[i], y[i], 0.5, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(layers, vec2<i32>(at.xy), 2, 0);
}
";

fn group_outlives_its_texture(full: bool) {
    let Some((device, queue)) = device() else {
        return;
    };
    if full {
        device.set_validation(gpu::Validation::Full);
    }
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("group life"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("group life"),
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
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });

    let group = {
        let size = gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: LAYERS,
        };
        let layers = device.create_texture(&gpu::TextureDescriptor {
            label: Some("group life layers"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba8Unorm,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Every layer written: the texture is not one that reads as zero, which a backend may keep
        // for its own reasons.
        let texels = (SIZE * SIZE) as usize;
        let mut data = Vec::with_capacity(texels * LAYERS as usize * 4);
        for layer in 0..LAYERS {
            let texel = match layer {
                LAYER => COLOUR,
                _ => [255, 0, 255, 255],
            };
            data.extend(std::iter::repeat_n(texel, texels).flatten());
        }
        queue.write_texture(
            layers.as_image_copy(),
            &data,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: Some(SIZE),
            },
            size,
        );
        queue.submit([]);
        let view = layers.create_view(&gpu::TextureViewDescriptor {
            dimension: Some(gpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("group life"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(&view),
            }],
        })
        // The texture and its view are dropped here; the group alone keeps them.
    };
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });

    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let targets: Vec<_> = (0..TARGETS).map(|_| target(&device, 1, usage)).collect();
    for (n, colour) in targets.iter().enumerate() {
        let view = colour.create_view(&Default::default());
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("group life"),
        });
        {
            let targets = [Some(gpu::ColorTarget::new(
                &view,
                gpu::LoadOp::Clear(gpu::Color::BLACK),
                gpu::StoreOp::Store,
            ))];
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("group life"),
                color: &targets,
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        let (bytes, row) = read(&device, &queue, encoder, colour);
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("target {n}: {error}");
        }
        for y in 0..SIZE {
            for x in 0..SIZE {
                let at = (y * row + x * 4) as usize;
                assert_eq!(bytes[at..at + 4], COLOUR, "target {n}, texel ({x}, {y})");
            }
        }
    }
    eprintln!("group life (full {full}): ok");
}

#[test]
fn a_bind_group_outlives_its_texture_with_full_validation() {
    group_outlives_its_texture(true);
}

#[test]
fn a_bind_group_outlives_its_texture() {
    group_outlives_its_texture(false);
}
