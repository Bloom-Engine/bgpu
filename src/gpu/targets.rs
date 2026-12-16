//! What a render pass draws into, described on the stack where the pass begins.

use super::{Color, Label, RenderPassTimestampWrites, TextureView};

/// What a target holds when the pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp<V> {
    Clear(V),
    Load,
}

/// What becomes of it when the pass ends. On a tiled GPU `Discard` saves
/// writing the target to memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOp {
    Store,
    Discard,
}

#[derive(Clone, Copy, Debug)]
pub struct ColorTarget<'a> {
    pub view: &'a TextureView,
    pub load: LoadOp<Color>,
    /// Of `view`. With a resolve target, `Discard` still resolves: only the samples are not kept.
    pub store: StoreOp,
    /// A view of one sample a texel, same format and size, that the samples of a multisampled
    /// `view` are averaged into when the pass ends: WebGPU's `resolveTarget`.
    pub resolve_target: Option<&'a TextureView>,
    /// The slice of a 3D `view` the pass draws into: WebGPU's `depthSlice`. A pass draws into
    /// one slice of a 3D texture, never into all. By WebGPU's rules, which the checks hold
    /// (`Diagnostics::checks`, debug builds, `Validation::Full`): only for a 3D view, required
    /// for one, less than the texture's depth at the view's mip, and one slice of a mip once
    /// a pass. With the checks off, a 3D view with no slice is drawn into at slice 0. In the
    /// browser the browser holds the rules, always.
    pub depth_slice: Option<u32>,
}

impl<'a> ColorTarget<'a> {
    /// Both ends are always said: there is no default to forget `Discard` in.
    #[inline(always)]
    pub fn new(view: &'a TextureView, load: LoadOp<Color>, store: StoreOp) -> Self {
        Self {
            view,
            load,
            store,
            resolve_target: None,
            depth_slice: None,
        }
    }

    /// Draws into slice `slice` of the 3D `view`: WebGPU's `depthSlice`.
    #[inline(always)]
    pub fn with_depth_slice(self, slice: u32) -> Self {
        Self {
            depth_slice: Some(slice),
            ..self
        }
    }

    /// Resolves the multisampled `view` into `resolve` when the pass ends.
    #[inline(always)]
    pub fn with_resolve_target(self, resolve: &'a TextureView) -> Self {
        Self {
            resolve_target: Some(resolve),
            ..self
        }
    }
}

/// A depth, stencil or depth-and-stencil target. `load` and `store` are of the depth; of a format
/// without depth they are not used.
#[derive(Clone, Copy, Debug)]
pub struct DepthTarget<'a> {
    pub view: &'a TextureView,
    pub load: LoadOp<f32>,
    pub store: StoreOp,
    /// Of the stencil, of a format that has one. `None` follows the depth's load: a clear of the
    /// depth clears the stencil to 0, a load (or a read-only depth) loads it; it is stored
    /// (`stencil_ops`).
    pub stencil: Option<(LoadOp<u32>, StoreOp)>,
    /// WebGPU's `depthReadOnly`: the pass tests against the depth and does not write it, and may
    /// sample it. It is loaded and kept, whatever `load` and `store` say.
    pub depth_read_only: bool,
    /// WebGPU's `stencilReadOnly`, as `depth_read_only` for the stencil.
    pub stencil_read_only: bool,
}

impl<'a> DepthTarget<'a> {
    #[inline(always)]
    pub fn new(view: &'a TextureView, load: LoadOp<f32>, store: StoreOp) -> Self {
        Self {
            view,
            load,
            store,
            stencil: None,
            depth_read_only: false,
            stencil_read_only: false,
        }
    }

    /// The depth is read, not written (`depth_read_only`).
    #[inline(always)]
    pub fn read_only_depth(self) -> Self {
        Self {
            depth_read_only: true,
            ..self
        }
    }

    /// The stencil is read, not written (`stencil_read_only`).
    #[inline(always)]
    pub fn read_only_stencil(self) -> Self {
        Self {
            stencil_read_only: true,
            ..self
        }
    }

    /// The depth's load and store as the backends apply them: loaded and kept when read-only.
    #[inline(always)]
    pub fn depth_ops(&self) -> (LoadOp<f32>, StoreOp) {
        match self.depth_read_only {
            true => (LoadOp::Load, StoreOp::Store),
            false => (self.load, self.store),
        }
    }

    /// No aspect of its format is written in the pass: the pass may sample it.
    pub fn read_only(&self) -> bool {
        let format = self.view.texture().format();
        (self.depth_read_only || !format.has_depth_aspect())
            && (self.stencil_read_only || !format.has_stencil_aspect())
    }

    /// The stencil's load and store.
    #[inline(always)]
    pub fn with_stencil(self, load: LoadOp<u32>, store: StoreOp) -> Self {
        Self {
            stencil: Some((load, store)),
            ..self
        }
    }

    /// The stencil's load and store as the backends apply them: `stencil`, or what follows from
    /// the depth's load.
    #[inline(always)]
    pub fn stencil_ops(&self) -> (LoadOp<u32>, StoreOp) {
        if self.stencil_read_only {
            return (LoadOp::Load, StoreOp::Store);
        }
        // Unsaid, it follows what the depth does: loaded when the depth is read-only.
        self.stencil.unwrap_or(match self.depth_ops().0 {
            LoadOp::Clear(_) => (LoadOp::Clear(0), StoreOp::Store),
            LoadOp::Load => (LoadOp::Load, StoreOp::Store),
        })
    }
}

/// The targets of one render pass. Nothing keeps them: a backend that needs an
/// object for them (a Vulkan framebuffer) finds it by the views' identity.
#[derive(Clone, Debug)]
pub struct RenderTargets<'a> {
    pub label: Label<'a>,
    /// By slot, at most `MAX_COLOR_TARGETS`. `None` leaves a slot empty that
    /// the pipelines' layout has.
    pub color: &'a [Option<ColorTarget<'a>>],
    pub depth: Option<DepthTarget<'a>>,
    pub timestamps: Option<RenderPassTimestampWrites<'a>>,
}

pub(super) const MAX_COLOR_TARGETS: usize = 8;

impl DepthTarget<'_> {
    /// The aspects (depth, stencil) the pass holds read-only, of those its format has.
    #[cfg_attr(bloom_webgpu, allow(dead_code))]
    pub(crate) fn read_only_aspects(&self) -> [bool; 2] {
        let format = self.view.texture().format();
        [
            self.depth_read_only && format.has_depth_aspect(),
            self.stencil_read_only && format.has_stencil_aspect(),
        ]
    }
}

/// What the depth-slice rules need of one colour target. The backend says it, since only it
/// knows its views.
#[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sliced {
    /// The texture: the same number for the same texture, another for another.
    pub texture: usize,
    /// The view's first mip, the one drawn into.
    pub mip: u32,
    /// Of a 3D view: the texture's depth at that mip. `None` for every other view.
    pub depth: Option<u32>,
    /// `ColorTarget::depth_slice`.
    pub slice: Option<u32>,
}

/// Why a pass's colour targets break WebGPU's rules of `depthSlice`, if they do: a slice on a
/// view that is not 3D, a 3D view without one, a slice past the depth at the view's mip, or one
/// slice of one mip of a texture twice. The browser checks the same on the web.
#[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
pub(crate) fn depth_slice_refused(
    label: Option<&str>,
    targets: &[Option<Sliced>],
) -> Option<String> {
    let pass = label.unwrap_or("(unlabeled)");
    for (index, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let why = match (target.depth, target.slice) {
            (None, None) => continue,
            (None, Some(slice)) => {
                format!("has depth slice {slice}, and its view is not of dimension 3D")
            }
            (Some(_), None) => "is a 3D view and names no depth slice".to_string(),
            (Some(depth), Some(slice)) if slice >= depth => {
                format!(
                    "has depth slice {slice}, and the texture is {depth} deep at the view's mip"
                )
            }
            (Some(_), Some(slice)) => {
                let twice = targets[..index].iter().flatten();
                let same = |other: &&Sliced| {
                    (other.texture, other.mip, other.slice)
                        == (target.texture, target.mip, Some(slice))
                };
                if twice.filter(same).count() == 0 {
                    continue;
                }
                format!(
                    "names depth slice {slice} of a mip that an earlier target of the pass names too"
                )
            }
        };
        return Some(format!(
            "gpu: render pass `{pass}`: colour target {index} {why} (gpu/targets.rs, `depth_slice`)"
        ));
    }
    None
}

/// The slice a backend draws into: none for a view that is not 3D, and for a 3D view the one
/// asked for, or 0 without one or past the depth (what the checks refuse, where they are off).
#[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
pub(crate) fn depth_slice(target: Sliced) -> Option<u32> {
    let depth = target.depth?;
    Some(target.slice.filter(|slice| *slice < depth).unwrap_or(0))
}

/// The aspects (depth, stencil) a pipeline writes, by WebGPU's rule: what a pass that holds
/// one read-only refuses (`writes_read_only`).
#[cfg_attr(bloom_webgpu, allow(dead_code))]
pub(crate) fn writes(
    state: Option<&crate::gpu::DepthStencilState>,
    cull_mode: Option<crate::gpu::Face>,
) -> [bool; 2] {
    state.map_or([false; 2], |state| {
        [
            !state.is_depth_read_only(),
            !state.is_stencil_read_only(cull_mode),
        ]
    })
}

/// What `set_pipeline` reports when a pipeline writes an aspect the pass holds read-only, as
/// WebGPU does (the browser checks it on the web). The pipeline is not set.
#[cfg_attr(bloom_webgpu, allow(dead_code))]
pub(crate) fn writes_read_only(pass: [bool; 2], pipeline: [bool; 2]) -> Option<String> {
    let aspect = match (pass[0] && pipeline[0], pass[1] && pipeline[1]) {
        (true, true) => "depth and stencil",
        (true, false) => "depth",
        (false, true) => "stencil",
        (false, false) => return None,
    };
    Some(format!(
        "set_pipeline: the pipeline writes the {aspect}, which the pass holds read-only"
    ))
}

/// Whether a pipeline of these targets blends with the blend constant: where a pass sets it to
/// WebGPU's 0 before that pipeline draws, if the pass has not set it. Other pipelines leave it
/// unset, so a pass that blends with no constant records nothing for it.
#[cfg_attr(not(any(bloom_vulkan, bloom_d3d12)), allow(dead_code))]
pub(crate) fn uses_blend_constant(targets: &[Option<crate::gpu::ColorTargetState>]) -> bool {
    use crate::gpu::BlendFactor as F;
    let constant = |factor| matches!(factor, F::Constant | F::OneMinusConstant);
    targets
        .iter()
        .flatten()
        .filter_map(|target| target.blend)
        .any(|blend| {
            [blend.color, blend.alpha]
                .iter()
                .any(|c| constant(c.src_factor) || constant(c.dst_factor))
        })
}

#[cfg(test)]
mod depth_slice_tests {
    use super::{depth_slice, depth_slice_refused, Sliced};

    fn target(texture: usize, depth: Option<u32>, slice: Option<u32>) -> Option<Sliced> {
        let mip = 0;
        Some(Sliced {
            texture,
            mip,
            depth,
            slice,
        })
    }

    #[test]
    fn the_rules_of_a_depth_slice() {
        let refused = |targets: &[Option<Sliced>]| depth_slice_refused(Some("p"), targets);
        // A 2D view with none, a 3D view with one in range, two slices of one view, a gap.
        assert_eq!(refused(&[target(1, None, None)]), None);
        assert_eq!(refused(&[target(1, Some(4), Some(3))]), None);
        let two = [
            target(1, Some(4), Some(1)),
            None,
            target(1, Some(4), Some(2)),
        ];
        assert_eq!(refused(&two), None);
        // The same slice of another mip of the texture.
        let mips = [
            target(1, Some(4), Some(1)),
            target(1, Some(2), Some(1)).map(|t| Sliced { mip: 1, ..t }),
        ];
        assert_eq!(refused(&mips), None);
        // The same slice of two textures.
        let views = [target(1, Some(4), Some(1)), target(2, Some(4), Some(1))];
        assert_eq!(refused(&views), None);

        let why = refused(&[target(1, None, Some(0))]).expect("a slice on a 2D view");
        assert!(why.contains("render pass `p`: colour target 0"), "{why}");
        assert!(why.contains("not of dimension 3D"), "{why}");
        let why = refused(&[None, target(1, Some(4), None)]).expect("a 3D view with no slice");
        assert!(
            why.contains("colour target 1 is a 3D view and names no depth slice"),
            "{why}"
        );
        // Slice 2 is there at mip 0 of a texture 4 deep, and not at mip 1, which is 2 deep.
        let why = refused(&[target(1, Some(2), Some(2))]).expect("a slice past the depth");
        assert!(
            why.contains("depth slice 2, and the texture is 2 deep"),
            "{why}"
        );
        let twice = [target(1, Some(4), Some(1)), target(1, Some(4), Some(1))];
        let why = refused(&twice).expect("one slice of one mip twice");
        assert!(
            why.contains("colour target 1 names depth slice 1 of a mip"),
            "{why}"
        );
    }

    #[test]
    fn the_slice_drawn_into() {
        let of = |depth, slice| {
            depth_slice(Sliced {
                texture: 1,
                mip: 0,
                depth,
                slice,
            })
        };
        assert_eq!(of(None, None), None);
        assert_eq!(of(None, Some(3)), None);
        assert_eq!(of(Some(4), Some(3)), Some(3));
        assert_eq!(of(Some(4), None), Some(0));
        assert_eq!(of(Some(4), Some(4)), Some(0));
    }
}
