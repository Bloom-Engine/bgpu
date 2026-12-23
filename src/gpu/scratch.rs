//! The memory acceleration structures are built in: how the meshes of one build call share it
//! (`plan`), and the buffers kept between builds (`Idle`; Vulkan keeps none).
//!
//! A mesh's build needs scratch memory of about its structure's size. Meshes built side by side
//! need the sum, so a level loaded in a few frames would take gigabytes for memory that is empty
//! afterwards. So past `LIMIT` the meshes build in groups, one after another in the same memory,
//! and a buffer no build has needed for a while is freed.

use std::ops::Range;

/// Meshes of one build call run side by side while their scratch memory is within this, in bytes;
/// a mesh that needs more by itself gets it, and the others may use as much. Measured on an M1 Max
/// with three frames in flight: at 256 MiB a load took as long as without groups, at 128 MiB and
/// 64 MiB some 7 to 9 % longer.
const LIMIT: u64 = 256 << 20;

#[cfg(test)]
thread_local! {
    /// For the tests: another limit for builds recorded by this thread.
    pub static LIMIT_HERE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

fn limit() -> u64 {
    #[cfg(test)]
    if let Some(limit) = LIMIT_HERE.get() {
        return limit;
    }
    LIMIT
}

/// Where each mesh of a build call works.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The meshes in their order. A group builds side by side, and waits for the one before it:
    /// they use the same memory.
    pub groups: Vec<Range<usize>>,
    /// Each mesh's place in the scratch memory.
    pub at: Vec<u64>,
    /// The scratch memory needed.
    pub bytes: u64,
}

/// `sizes` are the scratch bytes of each mesh, which starts at a multiple of `alignment`.
pub(crate) fn plan(sizes: &[u64], alignment: u64) -> Plan {
    plan_within(sizes, alignment, limit())
}

fn plan_within(sizes: &[u64], alignment: u64, limit: u64) -> Plan {
    let largest = sizes.iter().copied().max().unwrap_or(0);
    let limit = limit.max(largest);
    let mut plan = Plan {
        groups: Vec::with_capacity(1),
        at: Vec::with_capacity(sizes.len()),
        bytes: 0,
    };
    let (mut first, mut end) = (0, 0u64);
    for (i, size) in sizes.iter().enumerate() {
        let mut at = end.next_multiple_of(alignment);
        if at.saturating_add(*size) > limit && i > first {
            plan.groups.push(first..i);
            (first, at) = (i, 0);
        }
        plan.at.push(at);
        end = at + size;
        plan.bytes = plan.bytes.max(end);
    }
    if first < sizes.len() {
        plan.groups.push(first..sizes.len());
    }
    plan
}

#[cfg(test)]
pub(crate) use idle::UNUSED_FOR;
#[cfg(any(bloom_metal, bloom_d3d12, test))]
pub(crate) use idle::{Idle, Piece};

#[cfg(any(bloom_metal, bloom_d3d12, test))]
mod idle {
    /// Submissions (and polls that find the GPU idle) after which memory no build needed is freed: a
    /// second or two of frames.
    pub(crate) const UNUSED_FOR: u64 = 120;

    /// Memory this small is kept however long it is not needed.
    const SMALL: u64 = 1 << 20;

    /// Whether memory of `bytes` is worth its size to a build that needs `needed`. One that needs far
    /// less may use it, being there, but does not keep it.
    fn needs(needed: u64, bytes: u64) -> bool {
        needed >= bytes / 4
    }

    /// Buffers kept at most when no build uses them; past this the one longest not needed goes.
    const KEPT: usize = 16;

    /// A buffer to build in, with when it was last needed.
    #[derive(Debug)]
    pub(crate) struct Piece<T> {
        pub buffer: T,
        bytes: u64,
        needed: u64,
    }

    /// The buffers no build uses: the GPU is done with every one of them, so they can be lent or
    /// freed at any time.
    #[derive(Debug)]
    pub(crate) struct Idle<T> {
        pieces: Vec<Piece<T>>,
        now: u64,
        /// Buffers made, and the bytes of those not freed, lent ones too.
        #[cfg(test)]
        pub made: u64,
        #[cfg(test)]
        pub held: u64,
    }

    impl<T> Default for Idle<T> {
        fn default() -> Self {
            Self {
                pieces: Vec::new(),
                now: 0,
                #[cfg(test)]
                made: 0,
                #[cfg(test)]
                held: 0,
            }
        }
    }

    impl<T> Idle<T> {
        /// The smallest buffer of at least `bytes` (`Ok`). Without one the caller makes a buffer,
        /// after freeing what comes with `Err`: the largest one here, too small for this build, is
        /// replaced by the new one rather than kept beside it.
        pub fn take(&mut self, bytes: u64) -> Result<Piece<T>, Option<Piece<T>>> {
            let fits = (0..self.pieces.len())
                .filter(|&i| self.pieces[i].bytes >= bytes)
                .min_by_key(|&i| self.pieces[i].bytes);
            if let Some(i) = fits {
                let mut piece = self.pieces.swap_remove(i);
                if needs(bytes, piece.bytes) {
                    piece.needed = self.now;
                }
                return Ok(piece);
            }
            let largest = (0..self.pieces.len())
                .filter(|&i| self.pieces[i].bytes > SMALL)
                .max_by_key(|&i| self.pieces[i].bytes);
            Err(largest.map(|i| self.remove(i)))
        }

        fn old(&self, piece: &Piece<T>) -> bool {
            piece.bytes > SMALL && self.now - piece.needed > UNUSED_FOR
        }

        /// Takes one out to be freed.
        fn remove(&mut self, i: usize) -> Piece<T> {
            let piece = self.pieces.swap_remove(i);
            #[cfg(test)]
            {
                self.held -= piece.bytes;
            }
            piece
        }

        /// A buffer made for a build that found none here.
        pub fn made(&mut self, buffer: T, bytes: u64) -> Piece<T> {
            #[cfg(test)]
            {
                self.made += 1;
                self.held += bytes;
            }
            Piece {
                buffer,
                bytes,
                needed: self.now,
            }
        }

        /// The GPU is done with `piece`, or never saw it. What is returned is to be freed.
        pub fn give(&mut self, piece: Piece<T>) -> Option<Piece<T>> {
            // Lent whenever a submission was made, it was never here for `tick` to see.
            let old = self.old(&piece);
            self.pieces.push(piece);
            if old {
                return Some(self.remove(self.pieces.len() - 1));
            }
            if self.pieces.len() <= KEPT {
                return None;
            }
            let oldest = (0..self.pieces.len())
                .min_by_key(|&i| (self.pieces[i].needed, self.pieces[i].bytes));
            oldest.map(|i| self.remove(i))
        }

        /// A submission was made, or a poll found the GPU idle. What is returned was not needed
        /// for `UNUSED_FOR` of these, and is to be freed.
        pub fn tick(&mut self) -> Vec<Piece<T>> {
            self.now += 1;
            let mut old = Vec::new();
            for i in (0..self.pieces.len()).rev() {
                if self.old(&self.pieces[i]) {
                    old.push(self.remove(i));
                }
            }
            old
        }

        #[cfg(test)]
        pub fn bytes(&self) -> u64 {
            self.pieces.iter().map(|piece| piece.bytes).sum()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn meshes_within_the_limit_build_side_by_side() {
        let plan = plan_within(&[100, 300, 0, 50], 256, 4096);
        assert_eq!(plan.groups, [0..4]);
        assert_eq!(plan.at, [0, 256, 768, 768]);
        assert_eq!(plan.bytes, 818);
        assert!(plan_within(&[], 256, 4096).groups.is_empty());
    }

    #[test]
    fn past_the_limit_they_take_turns_in_the_same_memory() {
        let plan = plan_within(&[600, 300, 700, 100, 2000, 1500, 400, 200], 256, 1000);
        // The largest needs 2000, so the others may use that much.
        assert_eq!(plan.groups, [0..3, 3..4, 4..5, 5..7, 7..8]);
        assert_eq!(plan.at, [0, 768, 1280, 0, 0, 0, 1536, 0]);
        assert_eq!(plan.bytes, 2000);
    }

    #[test]
    fn a_plan_keeps_every_mesh_apart_from_its_group() {
        let sizes: Vec<u64> = (0..500u64).map(|i| (i * 7919) % 5000).collect();
        for limit in [0, 1, 4999, 20_000, u64::MAX] {
            let plan = plan_within(&sizes, 128, limit);
            assert_eq!(plan.at.len(), sizes.len());
            assert!(plan.bytes <= limit.max(4999));
            let mut next = 0;
            for group in &plan.groups {
                assert_eq!(group.start, next, "every mesh once, in order");
                next = group.end;
                let mut free = 0;
                for i in group.clone() {
                    assert!(plan.at[i] >= free && plan.at[i] % 128 == 0);
                    free = plan.at[i] + sizes[i];
                }
                assert!(free <= plan.bytes);
            }
            assert_eq!(next, sizes.len());
        }
    }

    /// An idle buffer of `bytes`.
    fn add(idle: &mut Idle<()>, bytes: u64) {
        let piece = idle.made((), bytes);
        assert!(idle.give(piece).is_none());
    }

    /// Lends a buffer for `bytes`, as a backend does, and says whether it was made.
    fn lend(idle: &mut Idle<()>, bytes: u64) -> (Piece<()>, bool) {
        match idle.take(bytes) {
            Ok(piece) => (piece, false),
            Err(_freed) => (idle.made((), bytes), true),
        }
    }

    #[test]
    fn the_smallest_that_fits_is_lent() {
        let mut idle = Idle::default();
        for bytes in [8 * MIB, 2 * MIB, 4 * MIB] {
            add(&mut idle, bytes);
        }
        let (piece, made) = lend(&mut idle, 3 * MIB);
        assert!(!made);
        assert_eq!(idle.bytes(), 10 * MIB, "the one of 4 MiB is out");
        idle.give(piece);
    }

    /// Small builds that use a large buffer because it is there do not keep it.
    #[test]
    fn a_large_buffer_goes_though_small_builds_use_it() {
        let mut idle = Idle::default();
        add(&mut idle, 512 * MIB);
        let mut made = 0;
        for frame in 0..1000 {
            let (piece, new) = lend(&mut idle, MIB / 2);
            made += usize::from(new);
            idle.tick();
            idle.give(piece);
            if frame > UNUSED_FOR + 1 {
                assert_eq!(idle.bytes(), MIB / 2, "frame {frame}");
            }
        }
        assert_eq!(made, 1, "one small buffer, for the large one");
    }

    #[test]
    fn a_buffer_that_is_needed_stays_and_a_small_one_always() {
        let mut idle = Idle::default();
        add(&mut idle, 40 * MIB);
        add(&mut idle, MIB / 4);
        for _ in 0..500 {
            assert!(idle.tick().is_empty());
            let (piece, made) = lend(&mut idle, 30 * MIB);
            assert!(!made);
            idle.give(piece);
        }
        assert_eq!(idle.bytes(), 40 * MIB + MIB / 4);
        let freed: usize = (0..500).map(|_| idle.tick().len()).sum();
        assert_eq!((freed, idle.bytes()), (1, MIB / 4));
    }

    #[test]
    fn a_larger_buffer_replaces_a_smaller_one() {
        let mut idle = Idle::default();
        for bytes in 2..100 {
            let (piece, made) = lend(&mut idle, bytes * MIB);
            assert!(made);
            idle.give(piece);
            assert_eq!(idle.bytes(), bytes * MIB);
        }
    }

    #[test]
    fn past_the_most_kept_the_longest_unneeded_goes() {
        let mut idle = Idle::default();
        let mut freed = 0;
        for i in 0..40 {
            idle.tick();
            let piece = idle.made((), 1000 + i);
            freed += usize::from(idle.give(piece).is_some());
        }
        assert_eq!(freed, 24);
        assert_eq!(idle.bytes(), (24..40).map(|i| 1000 + i).sum::<u64>());
        assert_eq!((idle.made, idle.held), (40, idle.bytes()));
    }
}
