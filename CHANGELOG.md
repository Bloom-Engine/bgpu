# Changes

## Unreleased

- **Metal: a new multisampled colour texture reads as zero, alpha included.** It was cleared to
  Metal's default colour, whose alpha is 1, so a pass that loaded it saw opaque black.
- **`gpu::commands_timed_out()` counts the commands the system stopped because the GPU took too
  long.** Metal reported such a stop only as a line on stderr, so a program could not act on it. The
  other backends read zero: there it loses the device, which the device-lost callback says.
- **Metal: a platform upscaler may be dropped while its frames are still on the GPU.** Its command
  buffers retain nothing, and nothing else held the scaler, so its history could be freed under
  work that still used it. The commands now hold it until they are done.
- **The memory acceleration structures are built in is given back, and a load uses less of it.**
  Metal kept up to eight such buffers of any size for good, and Direct3D 12 one with each command
  pool, grown by doubling: after a load of a million triangles a frame, hundreds of megabytes
  stayed. A buffer over 1 MiB that no build has needed for 120 submissions (or polls that find the
  GPU idle) is now freed, also while small builds use it for want of a smaller one; refits of the
  same meshes every frame still make no buffer. And the meshes of one
  `build_acceleration_structures` call whose scratch memory would pass 256 MiB together (or the
  largest mesh's, if that is more) build in groups, one after another in the same memory: Metal,
  Vulkan and Direct3D 12. Vulkan kept nothing and still does not.
- **A mesh's acceleration structure can be compacted.** Made with
  `AccelerationStructureFlags::ALLOW_COMPACTION` (and without `ALLOW_UPDATE`), it knows its compacted
  size once the GPU is done with its build: `Blas::compacted_size`, which never waits.
  `CommandEncoder::compact_blas` then makes a smaller copy to put in its place; the scenes that name
  the old one are given the copy and built again. `Blas::size` says what a structure takes. Metal,
  Vulkan and Direct3D 12; without the flag nothing changes, except that Metal now does something for
  a structure that had it. A backend of your own needs the three methods.
- **HDR ASTC has a feature of its own: `Features::TEXTURE_COMPRESSION_ASTC_HDR`.** Metal reports it
  on Apple6 GPUs and later (A13, M1), the family that makes `AstcChannel::Hdr` textures; Vulkan
  where the device has `VK_EXT_texture_compression_astc_hdr` and its feature, which a device asked
  for it is then made with; Direct3D 12 and the browser never. With `Validation::Full`, an HDR ASTC
  texture needs it, as in WebGPU, where `TEXTURE_COMPRESSION_ASTC` was asked before. A program
  could not tell where it might make one.
- **A bind group whose texture handle and view were dropped is no longer taken for a texture a pass
  draws to.** The check that a pass does not read what it draws to (`Diagnostics::checks`, debug
  builds, `Validation::Full`) named a texture by the address of the backend's state for it. On
  Metal a bind group keeps the textures it shows but not that state, so a render target made after
  the drop could come at the same address, and drawing with the group into it panicked ("binds ...
  of a texture it draws to"), or was a validation error. Every texture now has a number of its own
  on every backend, never given again.

## 0.1.0-alpha.7

- **Vulkan: a window that is gone when it is configured no longer aborts.** `Surface::configure`
  on a window the system has taken away (`ERROR_SURFACE_LOST_KHR`, `ERROR_NATIVE_WINDOW_IN_USE_KHR`;
  an Android app started behind the lock screen) leaves the surface without a swapchain, as for a
  minimised window: taking an image says `Outdated` until it is configured again. It panicked
  (Bloom-Engine/engine#776).
- **Acceleration-structure builds can be timed:** `CommandEncoder::build_acceleration_structures_timed`
  takes a compute pass's `ComputePassTimestampWrites`, the start written before the first build and
  the end after the scene's (Metal: the acceleration-structure pass's sample buffer; Vulkan and
  Direct3D 12: timestamps around the builds). A profiler that times passes by completion booked the
  builds' GPU time to whatever timed pass ended next.
- **Every vertex format of the WebGPU specification works on every backend.** Metal took 9 of the 41
  and Vulkan 23; a pipeline with another panicked ("no Metal vertex format for Snorm16x4").
- **Render targets are counted apart from other textures:** `gpu::memory::Kind::RenderTarget`, a
  texture with `RENDER_ATTACHMENT` usage. `Kind::Texture` counts the others, what compute passes
  write included; before, it counted both. A `match` over every `Kind` needs the new arm.
- **In the browser, a device with more features than asked for is accepted.** `request_device`
  refused a page's device whose features were not exactly those asked for; now only a missing
  feature is an error, and the message names it. The `Device` still reports only the features
  asked for. Limits must still match exactly.

## 0.1.0-alpha.6

- **iOS, tvOS and visionOS build again with the newest `libc`.** The process's footprint
  (`gpu::memory::State::footprint`) was read with `proc_pid_rusage`, which `libc` declares for
  macOS alone from 0.2.190, so a program that added bgpu for iOS did not compile. It is now read
  with Mach's `task_info`, which is public on all four systems. The number is the same.

## 0.1.0-alpha.5

- **`Device::memory_report()`:** live GPU memory by kind (`gpu::memory::MemoryReport`), with
  `not_counted()` naming the kinds the backend does not count. Metal counts every kind; Vulkan,
  Direct3D 12 and the browser's WebGPU count none so far and say so. The counts are the
  process's, as `gpu::memory::live` already was.
  **A backend of your own must add the method** (the API list, `src/gpu/api.rs`, has it): one that
  counts nothing returns `MemoryReport::default()`.
- **`gpu::PassTimings`:** GPU time by pass, over timestamp queries, on every backend that has
  `Features::TIMESTAMP_QUERY`. A program labels its passes (`render_pass`, `compute_pass`),
  calls `resolve` once a frame, and reads `FrameReport`s: each pass's beginning and end in
  nanoseconds, the time the GPU was busy in any of them, and how many passes were left out.
  `end_frame` and `take_reports` never wait and deliver a frame or more late; `wait_report`
  waits for this frame's. Each frame in flight has its own query set. No backend changes.
- **`ColorTarget::depth_slice`:** a pass draws into one slice of a 3D texture
  (`.with_depth_slice(n)`, WebGPU's `depthSlice`), on all four backends. Two targets of a pass
  may be two slices of one texture. WebGPU's rules are held where the checks are on
  (`Diagnostics::checks`, debug builds, `Validation::Full`): a slice only on a 3D view, less than
  the texture's depth at the view's mip, and a slice of a mip once a pass. In the browser the
  browser holds them.
  **Behaviour change:** with the checks on, a colour target that is a 3D view and names no slice
  is refused, as WebGPU refuses it. With the checks off it is drawn into at slice 0, on every
  backend; before, what happened was the backend's own (Vulkan takes no 3D view in a pass at all).
  Vulkan makes a 2D view of each slice drawn into and Direct3D 12 a render target view of it, at
  the slice's first pass, kept until the texture view is dropped.
  **A backend of your own** on one of bgpu's as its base gets this from the base. One written
  from scratch reads `depth_slice` in `begin_render` and draws into that slice, or refuses the
  pass in words: `ColorTarget` is shared, so nothing fails to compile if it does not.
- **Metal: `destroy` under Metal's debug layer.** With `Validation::Full` and `MTL_DEBUG_LAYER=1`
  (Xcode's API validation), destroying a buffer or texture that a refused or dropped command
  buffer had named stopped the program. Under that layer its memory now goes with its last handle
  and is not emptied early.
- **`map_async` waits for the buffer's own last use.** A buffer that can be mapped and otherwise
  only copied (`MAP_READ` or `MAP_WRITE` with `COPY_SRC`, `COPY_DST` or neither: a readback or
  an upload buffer) is mapped once the last submission that named it is done, on Metal, Vulkan
  and Direct3D 12. Before, it waited for every submission made before the call. A map after
  `Queue::write_buffer` to the buffer waits for the next submission, which carries the write;
  the next `poll` makes that submission if the program has not.
  A buffer with any other usage beside the mapping waits for everything, as before.
  **Behaviour change:** the callbacks of two maps may run in another order than the maps were
  asked for, and a readback's callback may run while later submissions are still running.
  `poll` with `Wait` and no submission still waits for everything. A backend of your own maps
  as it did: nothing is asked of it.

## 0.1.0-alpha.4

Since 0.1.0-alpha.3:

- **Vulkan on macOS (MoltenVK):** a surface made from an AppKit view gets a `CAMetalLayer`, as the
  Metal backend's does. Before, a surface made from a plain `NSView` offered no formats, and every
  `get_current_texture` came back `Outdated`.
- **Metal:** building an acceleration structure on a device without `EXPERIMENTAL_RAY_QUERY` (a
  virtual GPU, for one) is a panic that names the feature. Before, it was an Objective-C exception
  that aborted the process.
- **Metal:** an unused internal function is gone, and with it a warning in every Metal build.
- **The API list:** `src/gpu/api.rs` is bgpu's own list of what a backend provides (it was
  `interface.rs`, the engine's subset). A backend written from scratch works from this list.
- **Tests:** bgpu's API tests (`tests/`) take turns on WARP, Windows' software adapter, as the
  library's own tests already did: run in parallel there they die inside WARP's threads. Only the
  tests change; the library does not.
- **The repository:** bgpu is developed at <https://github.com/Bloom-Engine/bgpu>. Its conformance
  kit (`ci/kit.sh`) runs the tests on lavapipe (Linux and Windows), WARP and Metal; the workflow
  also holds formatting, clippy, a build of every target, and the browser's backend for wasm32.

No API was removed.
