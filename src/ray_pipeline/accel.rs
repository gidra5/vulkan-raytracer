use super::{
    gpu::{Buffer, Gpu},
    scene::Scene,
};
use ash::{extensions::khr, vk};
use vk::{
    AccelerationStructureTypeKHR as Kind, BufferUsageFlags as Usage,
    DeviceOrHostAddressConstKHR as Addr,
};

pub(super) struct Acceleration {
    pub handle: vk::AccelerationStructureKHR,
    address: u64,
    api: khr::AccelerationStructure,
    _storage: Buffer,
}
impl Drop for Acceleration {
    fn drop(&mut self) {
        unsafe {
            self.api.destroy_acceleration_structure(self.handle, None);
        }
    }
}

impl Acceleration {
    // The geometry input stays alive through the synchronous build. Only the
    // destination and referenced BLASes need to outlive the returned structure.
    unsafe fn build(
        gpu: &Gpu,
        kind: Kind,
        geometry: vk::AccelerationStructureGeometryKHR,
        count: u32,
    ) -> Self {
        let geometries = [geometry];
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::builder()
            .ty(kind)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(&geometries)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .build();
        let api = &gpu.accel;
        let sizes = api.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &[count],
        );
        let storage = gpu.buffer(
            sizes.acceleration_structure_size,
            Usage::ACCELERATION_STRUCTURE_STORAGE_KHR,
            None,
        );
        let handle = api
            .create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::builder()
                    .ty(kind)
                    .buffer(storage.handle)
                    .size(sizes.acceleration_structure_size),
                None,
            )
            .unwrap();
        let align = gpu.scratch_alignment;
        let scratch = gpu.buffer(
            sizes.build_scratch_size + align - 1,
            Usage::STORAGE_BUFFER,
            None,
        );
        info.scratch_data = vk::DeviceOrHostAddressKHR {
            device_address: scratch.address.div_ceil(align) * align,
        };
        info.dst_acceleration_structure = handle;
        let range = vk::AccelerationStructureBuildRangeInfoKHR::builder()
            .primitive_count(count)
            .build();
        gpu.submit(|cmd| {
            api.cmd_build_acceleration_structures(cmd, &[info], &[&[range]]);
            let barrier = vk::MemoryBarrier::builder()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR)
                .build();
            gpu.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                    | vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        });
        let address = api.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::builder()
                .acceleration_structure(handle),
        );
        Self {
            handle,
            address,
            api: api.clone(),
            _storage: storage,
        }
    }

    fn instance(&self, base: u32, record: u32) -> vk::AccelerationStructureInstanceKHR {
        vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
            },
            instance_custom_index_and_mask: vk::Packed24_8::new(base, 0xff),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(record, 0),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: self.address,
            },
        }
    }
}

pub(super) struct World {
    pub top: Acceleration,
    _bottom: [Acceleration; 2],
    pub materials: Buffer,
}
impl World {
    pub fn new(gpu: &Gpu) -> Self {
        let scene = Scene::new();
        let input = Usage::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let vertices = gpu.upload(&scene.vertices, input);
        let bounds = gpu.upload(&scene.bounds, input);
        let materials = gpu.upload(&scene.objects, Usage::STORAGE_BUFFER);
        let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::builder()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(Addr {
                device_address: vertices.address,
            })
            .vertex_stride(12)
            .max_vertex(scene.vertices.len() as u32 - 1)
            .index_type(vk::IndexType::NONE_KHR)
            .build();
        let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::builder()
            .data(Addr {
                device_address: bounds.address,
            })
            .stride(24)
            .build();
        let geometry = |ty, data| {
            vk::AccelerationStructureGeometryKHR::builder()
                .geometry_type(ty)
                .geometry(data)
                .flags(vk::GeometryFlagsKHR::OPAQUE)
                .build()
        };
        // Instance SBT offsets 0 and 1 select the triangle and procedural hit groups.
        unsafe {
            let room = Acceleration::build(
                gpu,
                Kind::BOTTOM_LEVEL,
                geometry(
                    vk::GeometryTypeKHR::TRIANGLES,
                    vk::AccelerationStructureGeometryDataKHR { triangles },
                ),
                (scene.vertices.len() / 3) as u32,
            );
            let spheres = Acceleration::build(
                gpu,
                Kind::BOTTOM_LEVEL,
                geometry(
                    vk::GeometryTypeKHR::AABBS,
                    vk::AccelerationStructureGeometryDataKHR { aabbs },
                ),
                scene.bounds.len() as u32,
            );
            let records = [
                room.instance(0, 0),
                spheres.instance((scene.vertices.len() / 6) as u32, 1),
            ];
            // Vulkan's 64-byte instance ABI has no padding: mat3x4, 2 packed words, address.
            assert_eq!(std::mem::size_of_val(&records), 128);
            let instances = gpu.upload(
                std::slice::from_raw_parts(records.as_ptr().cast::<u8>(), 128),
                input,
            );
            let data = vk::AccelerationStructureGeometryInstancesDataKHR::builder()
                .data(Addr {
                    device_address: instances.address,
                })
                .build();
            let top = Acceleration::build(
                gpu,
                Kind::TOP_LEVEL,
                geometry(
                    vk::GeometryTypeKHR::INSTANCES,
                    vk::AccelerationStructureGeometryDataKHR { instances: data },
                ),
                2,
            );
            Self {
                top,
                _bottom: [room, spheres],
                materials,
            }
        }
    }
}
