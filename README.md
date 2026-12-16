# bgpu — Bloom GPU

One set of native GPU backends behind a wgpu-shaped Rust API: **Metal**, **Vulkan**, **Direct3D 12** and
**WebGPU**, plus any backend plugged in through the external-backend seam. It is the GPU layer of the
[Bloom engine](https://github.com/Bloom-Engine/engine), usable on its own. Home page: [bgpu.dev](https://bgpu.dev).

**Status: alpha.** The API is the engine's, and it changes with it until 0.1.0. The plan, including what bgpu
still lacks for a WebGPU-API program, is [RFC 0004](https://github.com/Bloom-Engine/engine/blob/main/docs/rfc/0004-bgpu.md).

## One backend per build, chosen at compile time

| Platform | Target | Backend | Status |
|---|---|---|---|
| macOS | Apple's chips | Metal | supported |
| iOS and iPadOS | devices, simulators and Mac Catalyst on Apple's chips | Metal | supported |
| Apple TV (tvOS) | the device and its simulator, 64-bit ARM | Metal | supported |
| Apple Vision Pro (visionOS) | the simulator, 64-bit ARM | Metal | supported |
| | the device | Metal | builds, not yet run on hardware |
| Windows | x86_64 | Direct3D 12 | supported |
| | 64-bit ARM | Direct3D 12 | builds, not yet run on hardware |
| Linux | x86_64 | Vulkan 1.1 or later | supported |
| | 64-bit ARM | Vulkan 1.1 or later | builds, not yet run on hardware |
| Android | 64-bit ARM, and x86_64 for the emulators | Vulkan 1.1 or later | supported |
| Web | wasm32 with the feature `web` | WebGPU (the browser's) | supported |
| PlayStation | | a private backend, through the seam | in development |
| Xbox | | a private backend, through the seam | in development |
| Nintendo Switch | | a private backend, through the seam | in development |

Intel Macs and the x86_64 simulators also get Metal: they build in CI and have never run.

The console backends are not open source and are not in this repository. They are private crates that plug
in through the external-backend seam (the feature `external-backend`), which is resolved at compile time
like every other backend. The seam is public, so a backend of your own plugs in the same way; see
"Conformance" below.

A feature names another backend where the target has it: `vulkan-backend` (Vulkan on Windows, or on a Mac
over MoltenVK), `metal-native`, `d3d12-backend`, `webgpu-backend`. The types are the backend's own types:
no trait objects and no dispatch at run time. A target with no backend stops at compile time with a sentence
that says so. `build.rs` holds the table (`default_backend`).

A crate that depends on bgpu can learn the backend in its own build script: bgpu has `links = "bgpu"`, so
`DEP_BGPU_BACKEND` holds `bloom_metal`, `bloom_vulkan`, `bloom_d3d12` or `bloom_webgpu`.

## Using it

bgpu is on crates.io as an alpha. Name the version exactly: the API still changes between alphas
([CHANGELOG.md](CHANGELOG.md) says how).

```toml
[dependencies]
bgpu = "=0.1.0-alpha.4"
```

Or from git, for what is not released yet. Pin a `rev` for a build that must not move.

```toml
[dependencies]
bgpu = { git = "https://github.com/Bloom-Engine/bgpu", branch = "main" }
```

The names follow wgpu 29's (`Instance`, `Adapter`, `Device`, `Queue`, the descriptors), with these
differences:

- **Render passes.** A pass begins with `encoder.begin_render(&RenderTargets { .. })`, built from
  `ColorTarget::new(view, load, store)` and `DepthTarget`. There is no default store operation. A
  multisampled target resolves with `.with_resolve_target(&view)` (WebGPU's `resolveTarget`).
  A target that is a 3D view names the slice it draws into with `.with_depth_slice(n)` (WebGPU's
  `depthSlice`).
  A depth target's stencil takes its own load and store with `.with_stencil(load, store)`; left
  unsaid it follows the depth's load and is stored. A pass with occlusion queries begins with
  `encoder.begin_render_occluded(&targets, &query_set)`. A depth target a pass tests against without
  writing is `.read_only_depth()` (and `.read_only_stencil()`); the pass may sample it too.
- **Passes borrow their encoder**, as wgpu's did before `forget_lifetime`. A program that keeps a pass
  as an object of its own takes an owned one: `encoder.into_render_pass(|e| e.begin_render(&targets))`
  (or `into_compute_pass`) holds the encoder, `pass.with(|p| p.draw(0..3, 0..1))` records, and
  `pass.end()` gives the encoder back. The encoder is locked by its type, not at run time. Owned passes
  are `Send` where the backend's are (Metal, at least), and a layer reports its own validation errors,
  such as a call on a locked encoder, with `device.report_validation_error(..)` (not on the web, whose
  scopes are the browser's).
- **Fewer checks than WebGPU, unless asked.** bgpu validates what keeps the GPU safe (limits; usage conflicts
  within a pass as panics in debug builds or with `Diagnostics::checks`) and leaves the rest to the program.
  `device.set_validation(gpu::Validation::Full)` turns on WebGPU's costlier checks as validation errors: a
  texture drawn to and bound in one pass, depth targets included. With it, a recording error makes the command
  buffer invalid, and a submit carrying one submits nothing. A WebGPU-API program turns it on; the renderer
  leaves it off and pays nothing. bgpu-webgpu, RFC 0004 section 6, adds WebGPU's other promises on top.
  The switch is one way: a device with `Full` keeps it. With it, `set_pipeline` with a pipeline that failed to build is a
  recording error too (without it, a panic), and the draws and dispatches after it in that command buffer
  are skipped. And so is what needs a feature the device was not asked for: a compressed or
  `Depth32FloatStencil8` texture (made invalid, every use an error), a timestamp query set, a pipeline with
  `unclipped_depth` (not built), a counted indirect draw (a recording error). A surface configuration the
  surface does not allow (format, usage, view formats other than the sRGB twin, or a swapchain the driver
  refuses) is an error too, and leaves the surface unconfigured.
- **`destroy()` frees memory early only with `Validation::Full`.** On Vulkan and Metal, `Buffer::destroy` and
  `Texture::destroy` with `Full` free the memory once the work submitted so far is done; a command that
  names the object afterwards is a recording error, and a command buffer recorded before and submitted
  after is refused at the submit, as in WebGPU. **With validation off, `destroy()` frees no memory early:**
  it marks the object (mapping or writing it is then an error) and the memory goes with the last handle,
  as without `destroy`. A WebGPU-API program that counts on `destroy` for memory turns `Full` on. On
  D3D12 `destroy` only marks the object for now, with or without `Full`. A mapped buffer is not freed early.
- **`Device::destroy()`** waits for the work submitted so far, then loses the device with
  `DeviceLostReason::Destroyed`: the lost callback hears it once, before `destroy` returns. After it a
  submit, a write or a mapping does nothing (a mapping fails), what is made is invalid, and no error is
  reported. It frees what the device held for its work (finished submissions, staging, dropped objects);
  a buffer's or texture's own memory goes with its last handle, as without it. On the web it is the
  browser's `GPUDevice.destroy()`.
- **Mapping.** `mapped_at_creation` works on any buffer, `get_mapped_range_mut` writes a `MAP_WRITE`
  buffer after `map_async`, and `Buffer::map_state()` gives WebGPU's `Unmapped`, `Pending` or `Mapped`.
  `map_async` of a buffer whose usage is mapping and copying alone (a readback or an upload buffer) calls
  back once the last submission that named it is done; of a buffer with any other usage beside the mapping,
  once all the work submitted before it is done. bgpu does not refuse a buffer that is used while mapped:
  that check is the program's.
- **Errors and loss.** Error scopes are per device and per thread; `on_uncaptured_error`'s handler is per
  device. With no handler, an uncaught error ends the process. Work done on another thread for a call (a
  pipeline made on a worker) runs in `device.carry_error_scopes().run(..)`, taken where the call was made, so
  that place's scopes catch its errors. `set_device_lost_callback` hears a lost device once, also when it is
  set after the loss.
- **What is missing**, RFC 0004 sections 6 and 8:
  - errors from recording commands (today most are panics);
  - render bundles.

## A triangle

[`examples/triangle.rs`](examples/triangle.rs) draws one triangle into an offscreen texture on the build's
backend: `cargo run --example triangle`. The core of it:

```rust
let instance = bgpu::Instance::new(bgpu::InstanceDescriptor::new_without_display_handle());
let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;

let module = device.create_shader_module(bgpu::ShaderModuleDescriptor {
    label: Some("triangle"),
    source: bgpu::ShaderSource::Wgsl(SHADER.into()),
});
let pipeline = device.create_render_pipeline(&bgpu::RenderPipelineDescriptor {
    label: Some("triangle"),
    layout: None,
    vertex: bgpu::VertexState { module: &module, entry_point: Some("vs"),
                                compilation_options: Default::default(), buffers: &[] },
    primitive: Default::default(),
    depth_stencil: None,
    multisample: Default::default(),
    fragment: Some(bgpu::FragmentState { module: &module, entry_point: Some("fs"),
                                         compilation_options: Default::default(),
                                         targets: &[Some(format.into())] }),
    multiview_mask: None,
    cache: None,
});

let mut encoder = device.create_command_encoder(&Default::default());
{
    let color = [Some(bgpu::ColorTarget::new(&view, bgpu::LoadOp::Clear(bgpu::Color::BLACK),
                                             bgpu::StoreOp::Store))];
    let mut pass = encoder.begin_render(&bgpu::RenderTargets {
        label: Some("triangle"), color: &color, depth: None, timestamps: None,
    });
    pass.set_pipeline(&pipeline);
    pass.draw(0..3, 0..1);
}
queue.submit([encoder.finish()]);
```

To draw to a window, create a surface from a `raw-window-handle` window with
`instance.create_surface_unsafe(..)`. Then call `surface.configure(&device, &config)`, draw into
`surface.get_current_texture()`'s view, and call `present()`. The engine's platform crates
(`native/macos`, `native/linux`, `native/windows`, `native/android`) are complete examples.

## Options

A program says what it wants on the instance, in `InstanceDescriptor::options` (`gpu::Options`, made with
`Default` and set field by field):

- `adapter`: the adapters whose name holds this come first (Vulkan, Direct3D 12).
- `lacking`: what to do without, though the device has it, to run the smaller path: binding arrays, ray
  queries, shader model 6.x, residency sets, the platform upscaler.
- `debug` (`Diagnostics`): limit checks, Direct3D 12's debug layer, GPU-based validation and barrier checks,
  info and surface logs, per-pass counts, the HLSL of a refused shader, shaders that keep their own bounds
  checks (`shader_checks`, Vulkan), binding-array indices clamped in shaders (`array_checks`, Vulkan).
- `agility`: the Agility SDK Direct3D 12 makes devices with.
- `dxc_folder`: where Direct3D 12 finds DXC (`dxcompiler.dll`), before the program's folder, the system's
  search path and the newest Windows SDK.
- `shaders` (`CookedShaders`): a folder to record the shader requests in, a pack of cooked shaders to use, and
  whether a shader missing from it is an error (`strict`). See "Cooked shaders" below.

Two older switches, the `InstanceFlags` from wgpu, overlap with `debug`:

| Variable (`with_env`) | Variable (`Options::from_env`) | What it does |
|---|---|---|
| `BGPU_VALIDATION` (`InstanceFlags::VALIDATION`) | `BGPU_DEBUG_LAYER` (`Diagnostics::layer`) | Either turns on Direct3D 12's debug layer. `VALIDATION` also turns on Vulkan's validation layer. |
| `BGPU_DEBUG` (`InstanceFlags::DEBUG`) | none | Vulkan's debug messages and labels. |
| `BGPU_GPU_BASED_VALIDATION` (`InstanceFlags::GPU_BASED_VALIDATION`) | `BGPU_GPU_VALIDATION` (`Diagnostics::gpu_validation`) | Either turns on Direct3D 12's GPU-based validation, with its debug layer. |

```rust
let mut options = gpu::Options::default();
options.lacking.arrays = Some(true);
let instance = gpu::Instance::new(gpu::InstanceDescriptor {
    options,
    ..gpu::InstanceDescriptor::new_without_display_handle()
});
```

`InstanceDescriptor` is not `#[non_exhaustive]`, so that it can be written as a literal; write it with
`..InstanceDescriptor::new_without_display_handle()` (or another constructor), as a field added later breaks a
literal without it.

`Options::from_env()` reads the same from `BGPU_*` variables (its documentation lists them), and
`InstanceDescriptor::with_env()` adds what they say to what the program did not.

**Process-wide.** The limit checks, the per-pass counts, the barrier checks, the HLSL on error, the shader checks,
residency sets, the platform upscaler, the array checks, `dxc_folder` and all of `shaders` are read where no device is at hand, so they hold for the whole process.
`Instance::new` sets them, before any backend's; a second instance that says otherwise is a logged warning, and the
later word holds. A change holds for what is made or checked afterwards.

**Measurement.** A few switches change a backend only to compare it with itself. They are `BGPU_MEASURE_*`
variables, read only with the `measure` feature, which is off by default (`src/gpu/measure.rs` lists them).

## Memory

`device.memory_report()` gives the live GPU memory of the process by kind (textures, vertex, index,
uniform and other buffers, staging, the two kinds of acceleration structure), and
`report.not_counted()` names the kinds the backend does not count, so that "no bytes" and "not
counted" are different answers. Metal counts every kind. Vulkan, Direct3D 12 and the browser's
WebGPU count none so far.

## Cooked shaders

A backend cooks a shader (WGSL to SPIR-V, DXIL or a Metal library) when a pipeline asks for it. A pack made
offline saves that at run time:

1. Record what a run asks for: `instance.record_shader_requests(gpu::cook::FolderSink::new("requests"))`, or the
   option `shaders.record`. One `.request` file per shader.
2. Cook the folder for a backend: `gpu::cook::pack` (`gpu::cook::requests_in`, a `CookTarget`), which a build
   tool calls. It needs that backend's tools: `spirv-val` on `PATH` for Vulkan, Xcode's `xcrun` for Metal, DXC
   for Direct3D 12. A missing tool is a `CookError` that names it.
3. Ship the pack and use it: `instance.use_shader_pack(gpu::cook::ShaderPack::from_path("vulkan.pack")?, false)`,
   or the option `shaders.pack`. A shader the pack lacks is cooked in the process and said on stderr, or, if
   strict, is an error. A pack that is cut short or changed is an error from `ShaderPack`; a pack made by
   another build of the cooker is said once and not used.

Both hold for the whole process, as the options do.

## GPU time by pass

`gpu::PassTimings` times the passes a program labels, on any backend with
`Features::TIMESTAMP_QUERY` (ask for the feature when the device is made):

```rust
let mut timings = gpu::PassTimings::new(&device, &queue, 32); // None without the feature
// each frame, with `timings` as `Some(timings)`:
//   RenderTargets { timestamps: timings.render_pass("sky"), .. }
//   timings.resolve(&mut encoder);   after the last timed pass, before the submit
//   timings.end_frame(&device);      after the submit; never waits
//   timings.take_reports()           frames a frame or more old
```

A `FrameReport` holds each pass's beginning and end in nanoseconds from the frame's first pass,
`busy_ns()` (the passes' spans together, an overlap counted once), and counts of passes dropped
for want of room and skipped for want of an end. `wait_report` waits for the frame's own report;
the wait stops the CPU until the GPU is idle, so it changes what is measured.

## Environment variables

bgpu reads no `BLOOM_*` variable; what an option does not say is bgpu's default. The `BGPU_*` variables are read
only by `Options::from_env` and `InstanceDescriptor::with_env`, for a program that asks for them, and the
`BGPU_MEASURE_*` ones only with the `measure` feature.

## What stays resident

A program does nothing to keep its resources in GPU memory, and bgpu has no residency call.

- Whatever a pass or a bind group names is resident while the GPU uses it: buffers, textures, the members of
  binding arrays, and the meshes under a ray scene (`create_tlas`), which no pass names one by one.
- On Metal the meshes of a ray scene are in a residency set where the system has them (macOS 15, iOS 18 and
  later) and are named to each pass otherwise. `Options.lacking.residency_sets` switches the set off, to
  compare.
- bgpu never evicts a live resource, on any backend. Vulkan, Direct3D 12 and the browser's WebGPU have no code
  that changes what is resident: memory stays as those APIs keep it by default (Direct3D 12's `Evict` and
  `MakeResident` are not called). A program that runs short of GPU memory has to let go of resources itself;
  `gpu::memory` says what is live, by kind, where the backend counts it.

## Conformance

What every backend must do, and how to check it (RFC 0004, section 5):

- **The API list**, [`src/gpu/api.rs`](src/gpu/api.rs): one entry per public type and method, compiled against
  the backend and never called. A backend without one of them fails to build under the entry's name. A backend
  written from scratch starts from [`tests/external_backend_template`](tests/external_backend_template), which
  has every entry with a `todo!()` body.
- **The tests**: the library's (`cargo test --lib`) and the API's in [`tests/`](tests), which use only bgpu's
  public API. Ten golden pictures are among them (`tests/golden.rs`), judged by a tolerance: a mean channel
  difference up to 2 of 255, and at most 1 % of channels more than 32 apart. `BGPU_UPDATE_GOLDEN=1` writes
  new ones, and a failing picture leaves a `.actual.png` beside its golden.
- **The kit**: `ci/kit.sh lavapipe-linux|lavapipe-windows|warp|metal` runs all of it on one device and holds
  each test to the lines it prints when it has really run. It exits 0 when every row passed, 1 when a test
  failed, and 2 with "KIT PROVED NOTHING: <why>" when a row ran nothing it could prove. CI runs it on all four
  (`.github/workflows/bgpu.yml`); on another device, run it by hand.
- **Device-free tests** say "skip: ..." and pass. `BGPU_TESTS_REQUIRED=1` makes a missing device a failure.

## Licence

MIT, like the rest of the repository.
