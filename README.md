# bgpu

Bloom GPU: native GPU backends (Metal, Vulkan, Direct3D 12, WebGPU) behind a wgpu-shaped API, with the backend chosen at compile time. It is the GPU layer of the [Bloom engine](https://github.com/Bloom-Engine/engine), usable without the engine.

**The code is not here yet.** For now it lives in the engine repository at [`native/bgpu`](https://github.com/Bloom-Engine/engine/tree/main/native/bgpu), where the engine and bgpu still change together. It moves here, with its history, once bgpu has its own conformance suite (step 5 of the [design](https://github.com/Bloom-Engine/engine/blob/main/docs/rfc/0004-bgpu.md)).

Use it today:

```toml
[dependencies]
bgpu = "0.1.0-alpha.1"
```

Please open issues and pull requests in [Bloom-Engine/engine](https://github.com/Bloom-Engine/engine) until the move. Tracking issue: [engine#416](https://github.com/Bloom-Engine/engine/issues/416).

License: MIT.
