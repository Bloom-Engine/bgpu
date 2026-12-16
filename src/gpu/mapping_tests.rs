//! Mapping on the build's backend, through the facade only (`mapping.rs`): a buffer mapped when made
//! in memory the CPU does not see, one in memory it does, and write mapping by `map_async`. Each
//! writes a pattern, copies it into a readback buffer and compares the bytes; each checks the
//! states WebGPU names on the way.
//!
//! Without an adapter it says so on a "skip:" line and proves nothing; with
//! `BGPU_TESTS_REQUIRED=1` (the vulkan-lavapipe job), or on a macOS CI runner, that is a
//! failure, as in `clear_tests.rs`.

use crate::gpu::{self, BufferMapState, BufferUsages};

const SIZE: u64 = 256;

fn device() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let found =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()
            .and_then(|adapter| {
                let info = adapter.get_info();
                eprintln!("mapping: {} ({:?})", info.name, info.backend);
                pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
            });
    if found.is_none() {
        // A macOS CI runner always has a GPU (Metal), so none there is a failure.
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "mapping: no device on a macOS CI runner"
        );
        crate::test_device::proved_nothing("mapping: no device");
    }
    found
}

fn pattern(seed: u8) -> Vec<u8> {
    (0..SIZE as usize)
        .map(|at| (at as u8).wrapping_mul(7).wrapping_add(seed))
        .collect()
}

fn wait(device: &gpu::Device) {
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
}

/// Maps `buffer` for `mode` and waits, checking the state goes `Pending`, then `Mapped`.
fn map(device: &gpu::Device, buffer: &gpu::Buffer, mode: gpu::MapMode) {
    let (send, receive) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(mode, move |result| {
        let _ = send.send(result);
    });
    assert_eq!(buffer.map_state(), BufferMapState::Pending);
    wait(device);
    receive
        .recv()
        .expect("the map callback ran")
        .expect("the buffer mapped");
    assert_eq!(buffer.map_state(), BufferMapState::Mapped);
    assert_eq!(
        buffer.clone().map_state(),
        BufferMapState::Mapped,
        "a clone sees the same state"
    );
}

/// `from`'s bytes, copied by the GPU into a readback buffer.
fn read_back(device: &gpu::Device, queue: &gpu::Queue, from: &gpu::Buffer) -> Vec<u8> {
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("mapping readback"),
        size: SIZE,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("mapping readback"),
    });
    encoder.copy_buffer_to_buffer(from, 0, &readback, 0, SIZE);
    queue.submit(Some(encoder.finish()));
    map(device, &readback, gpu::MapMode::Read);
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    readback.unmap();
    assert_eq!(readback.map_state(), BufferMapState::Unmapped);
    bytes
}

fn mapped_when_made(device: &gpu::Device, usage: BufferUsages) -> gpu::Buffer {
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("mapped when made"),
        size: SIZE,
        usage,
        mapped_at_creation: true,
    });
    assert_eq!(buffer.map_state(), BufferMapState::Mapped);
    buffer
}

#[test]
fn a_buffer_mapped_when_made_holds_what_was_written() {
    let Some((device, queue)) = device() else {
        return;
    };
    // GPU memory (written at `unmap` through the queue), then memory the CPU sees.
    let cases = [
        ("gpu memory", BufferUsages::STORAGE | BufferUsages::COPY_SRC),
        // No MAP_* usage, as a uniform buffer filled once (review of pull request 457).
        ("uniform", BufferUsages::UNIFORM | BufferUsages::COPY_SRC),
        (
            "cpu memory",
            BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
        ),
    ];
    for (seed, (what, usage)) in cases.into_iter().enumerate() {
        let buffer = mapped_when_made(&device, usage);
        {
            let mut range = buffer.slice(..).get_mapped_range_mut();
            assert!(
                range.iter().all(|&byte| byte == 0),
                "{what}: zeroed when made"
            );
            range.copy_from_slice(&pattern(seed as u8));
        }
        buffer.unmap();
        assert_eq!(buffer.map_state(), BufferMapState::Unmapped);
        assert_eq!(
            read_back(&device, &queue, &buffer),
            pattern(seed as u8),
            "{what}"
        );
        eprintln!("mapping: mapped when made, {what}: ok");
    }
}

#[test]
fn map_async_for_writing_reaches_the_gpu() {
    let Some((device, queue)) = device() else {
        return;
    };
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("mapped to write"),
        size: SIZE,
        usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    assert_eq!(buffer.map_state(), BufferMapState::Unmapped);
    for seed in [3, 9] {
        map(&device, &buffer, gpu::MapMode::Write);
        // Half a range at a time: the second half starts where the first ends.
        let all = pattern(seed);
        let half = SIZE / 2;
        buffer
            .slice(..half)
            .get_mapped_range_mut()
            .copy_from_slice(&all[..half as usize]);
        buffer
            .slice(half..)
            .get_mapped_range_mut()
            .copy_from_slice(&all[half as usize..]);
        buffer.unmap();
        assert_eq!(buffer.map_state(), BufferMapState::Unmapped);
        assert_eq!(read_back(&device, &queue, &buffer), all, "seed {seed}");
    }
    eprintln!("mapping: map_async to write: ok");
}

/// A buffer of `usage`, not mapped.
#[cfg(not(bloom_external))]
fn buffer(device: &gpu::Device, label: &str, usage: BufferUsages) -> gpu::Buffer {
    device.create_buffer(&gpu::BufferDescriptor {
        label: Some(label),
        size: SIZE,
        usage,
        mapped_at_creation: false,
    })
}

/// Starts a map of `buffer` to read; the flag is set when the callback has run.
#[cfg(not(bloom_external))]
fn map_later(buffer: &gpu::Buffer) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    let called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = called.clone();
    buffer
        .slice(..)
        .map_async(gpu::MapMode::Read, move |result| {
            result.expect("the buffer mapped");
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        });
    called
}

/// `map_async` waits for the last submission that used the buffer, not for all of them
/// (`life.rs`). What it waits for is read through the buffer's `Life`, so nothing here hangs on
/// how fast the GPU is. Not through an external backend: mapping is the backend's own there.
#[cfg(not(bloom_external))]
#[test]
fn map_async_waits_for_the_buffers_own_last_use() {
    use std::sync::atomic::Ordering::SeqCst;
    let Some((device, queue)) = device() else {
        return;
    };
    let readback = BufferUsages::COPY_DST | BufferUsages::MAP_READ;
    let source = buffer(
        &device,
        "source",
        BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    let (first, second) = (
        buffer(&device, "first", readback),
        buffer(&device, "second", readback),
    );
    let bytes = pattern(41);
    queue.write_buffer(&source, 0, &bytes);
    assert!(first.life().tracked() && second.life().tracked());
    assert!(!source.life().tracked(), "it cannot be mapped");
    assert_eq!(first.life().last_use(), 0, "nothing has used it");

    let copy = |to: &gpu::Buffer| {
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("last use"),
        });
        encoder.copy_buffer_to_buffer(&source, 0, to, 0, SIZE);
        queue.submit(Some(encoder.finish()))
    };
    let one = copy(&first);
    assert_eq!(first.life().last_use(), one.number());
    let two = copy(&second);
    assert!(two.number() > one.number());
    assert_eq!(
        first.life().last_use(),
        one.number(),
        "a submission that did not name it is not its last use"
    );
    assert_eq!(second.life().last_use(), two.number());

    // Its own submission done is enough: the wait is for that one alone.
    let called = map_later(&first);
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: Some(one),
        timeout: None,
    });
    assert!(
        called.load(SeqCst),
        "the map called back once the submission that used the buffer was done"
    );
    assert_eq!(first.slice(..).get_mapped_range().to_vec(), bytes);
    first.unmap();

    // Never used: the next poll calls back, whatever else runs.
    let unused = buffer(&device, "unused", readback);
    let called = map_later(&unused);
    let _ = device.poll(gpu::PollType::Poll);
    assert!(
        called.load(SeqCst),
        "a buffer nothing used maps at the next poll"
    );
    unused.unmap();

    // A buffer that can be mapped and is more than copied: its last use is not kept, and it
    // waits for all that is submitted, as before.
    let both = buffer(
        &device,
        "vertex",
        BufferUsages::MAP_WRITE | BufferUsages::VERTEX,
    );
    assert!(!both.life().tracked());
    map(&device, &both, gpu::MapMode::Write);
    both.unmap();
    wait(&device);
    eprintln!("mapping: last use: ok");
}

/// `Queue::write_buffer` is carried by the next submission: a map after it waits for that one.
#[cfg(not(bloom_external))]
#[test]
fn map_async_after_write_buffer_waits_for_the_write() {
    use std::sync::atomic::Ordering::SeqCst;
    let Some((device, queue)) = device() else {
        return;
    };
    let written = buffer(
        &device,
        "written",
        BufferUsages::COPY_DST | BufferUsages::MAP_READ,
    );
    let before = queue.submit(None);
    let bytes = pattern(97);
    queue.write_buffer(&written, 0, &bytes);
    assert_eq!(written.life().last_use(), before.number() + 1);
    let called = map_later(&written);
    assert!(!called.load(SeqCst), "the write is not submitted yet");
    assert_eq!(written.map_state(), BufferMapState::Pending);
    // A program that only polls, and submits nothing more: the poll sends the write, so the map
    // does call back.
    let started = std::time::Instant::now();
    while !called.load(SeqCst) {
        let _ = device.poll(gpu::PollType::Poll);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(20),
            "polls alone did not map a buffer written by write_buffer"
        );
        std::thread::yield_now();
    }
    assert_eq!(
        queue.submit(None).number(),
        before.number() + 2,
        "the poll made the submission that carried the write"
    );
    assert_eq!(written.slice(..).get_mapped_range().to_vec(), bytes);
    written.unmap();
    eprintln!("mapping: write then map: ok");
}
