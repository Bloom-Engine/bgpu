//! New memory reads as zero: a multisampled colour texture that nothing has written, loaded by a
//! pass and resolved.

mod common;

use bgpu::gpu;

#[test]
fn a_new_multisampled_texture_is_zero() {
    let Some((_adapter, device, queue)) = common::device(gpu::Features::empty()) else {
        return;
    };
    let samples = device.create_texture(&gpu::TextureDescriptor {
        label: Some("samples"),
        size: gpu::Extent3d {
            width: common::SIZE,
            height: common::SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 4,
        dimension: gpu::TextureDimension::D2,
        format: common::FORMAT,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = common::target(&device, 1);
    let samples_view = samples.create_view(&Default::default());
    let view = target.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    let color = [Some(
        gpu::ColorTarget::new(&samples_view, gpu::LoadOp::Load, gpu::StoreOp::Store)
            .with_resolve_target(&view),
    )];
    drop(encoder.begin_render(&gpu::RenderTargets {
        label: None,
        color: &color,
        depth: None,
        timestamps: None,
    }));
    let rgba = common::read(&device, &queue, encoder, &target, 0);
    assert!(
        rgba.chunks_exact(4).all(|texel| texel == [0, 0, 0, 0]),
        "the first texel is {:?}",
        &rgba[..4]
    );
}
