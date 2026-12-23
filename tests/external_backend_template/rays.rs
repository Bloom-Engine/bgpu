//! Acceleration structures for ray queries.
#![allow(unused_variables)]

use super::commands::CommandEncoder;
use super::device::Device;
use crate::gpu::{
    BlasGeometries, BlasGeometrySizeDescriptors, CreateBlasDescriptor, CreateTlasDescriptor,
};

#[derive(Clone, Debug)]
pub struct Blas {}

#[derive(Debug)]
pub struct Tlas {}

#[derive(Clone, Debug)]
pub struct TlasInstance {}

/// What a mesh is built from.
pub struct BlasBuildEntry<'a> {
    pub blas: &'a Blas,
    pub geometry: BlasGeometries<'a>,
}

impl Blas {
    /// The bytes the structure takes on the GPU.
    pub fn size(&self) -> u64 {
        todo!()
    }

    /// What it would take compacted, once the GPU is known to be done with its last build. Never
    /// waits. A backend that does not compact answers `None`.
    pub fn compacted_size(&self) -> Option<u64> {
        todo!()
    }
}

impl TlasInstance {
    /// `transform` is 3 rows of 4. A query sees the instance if its mask shares a bit with `mask`.
    pub fn new(blas: &Blas, transform: [f32; 12], custom_data: u32, mask: u8) -> Self {
        todo!()
    }
}

impl Tlas {
    pub fn set(&mut self, index: usize, instance: Option<TlasInstance>) {
        todo!()
    }
    pub fn is_set(&self, index: usize) -> bool {
        todo!()
    }
}

impl Device {
    pub fn create_blas(
        &self,
        desc: &CreateBlasDescriptor<'_>,
        sizes: BlasGeometrySizeDescriptors,
    ) -> Blas {
        todo!()
    }
    pub fn create_tlas(&self, desc: &CreateTlasDescriptor<'_>) -> Tlas {
        todo!()
    }
}

impl CommandEncoder {
    /// A compacted copy of `blas`, for what is recorded after this. A backend that does not compact
    /// answers `Err(CompactBlasError::NotReady)`.
    pub fn compact_blas(&mut self, blas: &Blas) -> Result<Blas, crate::gpu::CompactBlasError> {
        todo!()
    }

    pub fn build_acceleration_structures<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        todo!()
    }

    /// As `build_acceleration_structures`, with the builds' start and end written to a timestamp
    /// query set as a compute pass's would be.
    pub fn build_acceleration_structures_timed<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
        timestamp_writes: Option<crate::gpu::ComputePassTimestampWrites<'_>>,
    ) {
        todo!()
    }
}
