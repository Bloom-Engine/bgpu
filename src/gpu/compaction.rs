//! What every backend with ray queries keeps of a mesh's compaction: whether it was asked for, and
//! the size the GPU gave for the last build.
//!
//! The size is written on the GPU's timeline after the build and read by the CPU once the
//! submission is done and swept up, by dropping what the backend kept for it (`Pending`). Nothing
//! waits for it. A build recorded meanwhile makes an older build's size worthless, so each
//! build has a number and only the last one's size is taken.

/// Why `CommandEncoder::compact_blas` made nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactBlasError {
    /// The structure was made without `AccelerationStructureFlags::ALLOW_COMPACTION`.
    NotAllowed,
    /// It was made with `ALLOW_UPDATE`: a structure that is refitted is not compacted.
    Updatable,
    /// Its compacted size is not known yet: it was not built, or the GPU is not known to be done
    /// with its last build. Ask again after a later `Device::poll` or submission.
    NotReady,
    /// It is a compacted structure already.
    AlreadyCompacted,
}

impl std::fmt::Display for CompactBlasError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotAllowed => "the BLAS was made without ALLOW_COMPACTION",
            Self::Updatable => "the BLAS was made with ALLOW_UPDATE and may be refitted",
            Self::NotReady => "the compacted size of the BLAS is not known yet",
            Self::AlreadyCompacted => "the BLAS is compacted already",
        })
    }
}

impl std::error::Error for CompactBlasError {}

#[cfg(any(bloom_metal, bloom_vulkan, bloom_d3d12))]
pub(crate) use state::{Pending, State};

#[cfg(any(bloom_metal, bloom_vulkan, bloom_d3d12))]
mod state {
    use super::*;
    use crate::gpu::AccelerationStructureFlags;
    use std::sync::{Arc, Mutex};

    #[derive(Debug)]
    enum Kind {
        /// Compaction is not possible, and why.
        Never(CompactBlasError),
        /// The number of the last build recorded, and its compacted size when known.
        Asked(Arc<Mutex<(u64, Option<u64>)>>),
    }

    #[derive(Debug)]
    pub(crate) struct State(Kind);

    /// The last build's compacted size, to be given when the GPU is done.
    #[derive(Debug)]
    pub(crate) struct Pending {
        of: Arc<Mutex<(u64, Option<u64>)>>,
        build: u64,
    }

    impl State {
        /// Of a new structure.
        pub fn new(flags: AccelerationStructureFlags) -> Self {
            Self(
                if !flags.contains(AccelerationStructureFlags::ALLOW_COMPACTION) {
                    Kind::Never(CompactBlasError::NotAllowed)
                } else if flags.contains(AccelerationStructureFlags::ALLOW_UPDATE) {
                    Kind::Never(CompactBlasError::Updatable)
                } else {
                    Kind::Asked(Arc::default())
                },
            )
        }

        /// Of a structure that compaction made.
        pub fn compacted() -> Self {
            Self(Kind::Never(CompactBlasError::AlreadyCompacted))
        }

        /// A build is recorded: the size known so far is void. `Some` if the build's compacted
        /// size is to be asked of the GPU.
        pub fn build(&self) -> Option<Pending> {
            match &self.0 {
                // It has no room for a build.
                Kind::Never(CompactBlasError::AlreadyCompacted) => {
                    panic!("gpu: a compacted BLAS cannot be built again; make a new one")
                }
                Kind::Never(_) => None,
                Kind::Asked(of) => {
                    let mut last = of.lock().unwrap_or_else(|e| e.into_inner());
                    *last = (last.0 + 1, None);
                    Some(Pending {
                        of: of.clone(),
                        build: last.0,
                    })
                }
            }
        }

        pub fn size(&self) -> Result<u64, CompactBlasError> {
            match &self.0 {
                Kind::Never(why) => Err(*why),
                Kind::Asked(of) => of
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .1
                    .ok_or(CompactBlasError::NotReady),
            }
        }
    }

    impl Pending {
        /// What the GPU wrote: 0, as the memory was before, if the commands never ran.
        pub fn give(&self, bytes: u64) {
            let mut last = self.of.lock().unwrap_or_else(|e| e.into_inner());
            if bytes != 0 && last.0 == self.build {
                last.1 = Some(bytes);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use AccelerationStructureFlags as F;

        #[test]
        fn only_the_last_build_gives_a_size() {
            let state = State::new(F::ALLOW_COMPACTION);
            assert_eq!(state.size(), Err(CompactBlasError::NotReady));
            let first = state.build().expect("asked");
            let second = state.build().expect("asked");
            first.give(100);
            assert_eq!(state.size(), Err(CompactBlasError::NotReady));
            // Commands that never ran.
            second.give(0);
            assert_eq!(state.size(), Err(CompactBlasError::NotReady));
            second.give(200);
            assert_eq!(state.size(), Ok(200));
            // Built again: the size is void.
            let _third = state.build();
            assert_eq!(state.size(), Err(CompactBlasError::NotReady));
        }

        #[test]
        fn nothing_is_asked_of_a_structure_that_did_not_ask_or_is_refitted() {
            for (flags, why) in [
                (F::PREFER_FAST_TRACE, CompactBlasError::NotAllowed),
                (
                    F::ALLOW_COMPACTION | F::ALLOW_UPDATE,
                    CompactBlasError::Updatable,
                ),
            ] {
                let state = State::new(flags);
                assert!(state.build().is_none());
                assert_eq!(state.size(), Err(why));
            }
        }

        #[test]
        #[should_panic(expected = "cannot be built again")]
        fn a_compacted_structure_is_not_built() {
            State::compacted().build();
        }
    }
}
