use super::{
    accel::World,
    gpu::{Buffer, Gpu},
    Params,
};
use ash::vk::{
    self, DescriptorType as Type, RayTracingShaderGroupTypeKHR as Group, ShaderStageFlags as Stage,
};
use std::{ffi::CStr, io::Cursor};

pub(super) struct Program {
    device: ash::Device,
    descriptor_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    _table: Buffer,
    regions: [vk::StridedDeviceAddressRegionKHR; 3],
}

impl Program {
    pub fn new(gpu: &Gpu, world: &World) -> Self {
        unsafe {
            let d = &gpu.device;
            let binding = |i, ty, stages| {
                vk::DescriptorSetLayoutBinding::builder()
                    .binding(i)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(stages)
                    .build()
            };
            let bindings = [
                binding(0, Type::ACCELERATION_STRUCTURE_KHR, Stage::RAYGEN_KHR),
                binding(
                    1,
                    Type::STORAGE_BUFFER,
                    Stage::RAYGEN_KHR | Stage::CLOSEST_HIT_KHR | Stage::INTERSECTION_KHR,
                ),
                binding(2, Type::STORAGE_BUFFER, Stage::RAYGEN_KHR),
            ];
            let descriptor_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::builder().bindings(&bindings),
                    None,
                )
                .unwrap();
            let layouts = [descriptor_layout];
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: Type::ACCELERATION_STRUCTURE_KHR,
                    descriptor_count: 1,
                },
                vk::DescriptorPoolSize {
                    ty: Type::STORAGE_BUFFER,
                    descriptor_count: 2,
                },
            ];
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::builder()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::builder()
                        .descriptor_pool(pool)
                        .set_layouts(&layouts),
                )
                .unwrap()[0];
            let handles = [world.top.handle];
            let mut as_data = vk::WriteDescriptorSetAccelerationStructureKHR::builder()
                .acceleration_structures(&handles);
            let mut as_write = vk::WriteDescriptorSet::builder()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(Type::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_data)
                .build();
            as_write.descriptor_count = 1;
            let objects = [vk::DescriptorBufferInfo {
                buffer: world.materials.handle,
                offset: 0,
                range: vk::WHOLE_SIZE,
            }];
            let scene_write = vk::WriteDescriptorSet::builder()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(Type::STORAGE_BUFFER)
                .buffer_info(&objects)
                .build();
            d.update_descriptor_sets(&[as_write, scene_write], &[]);

            let constants = [vk::PushConstantRange {
                stage_flags: Stage::RAYGEN_KHR,
                offset: 0,
                size: std::mem::size_of::<Params>() as u32,
            }];
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::builder()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&constants),
                    None,
                )
                .unwrap();
            let main = CStr::from_bytes_with_nul(b"main\0").unwrap();
            let shader = |stage, bytes: &[u8]| {
                let code = ash::util::read_spv(&mut Cursor::new(bytes)).unwrap();
                let module = d
                    .create_shader_module(&vk::ShaderModuleCreateInfo::builder().code(&code), None)
                    .unwrap();
                vk::PipelineShaderStageCreateInfo::builder()
                    .stage(stage)
                    .module(module)
                    .name(main)
                    .build()
            };
            let stages = [
                shader(
                    Stage::RAYGEN_KHR,
                    include_bytes!(concat!(env!("OUT_DIR"), "/path.rgen.spv")),
                ),
                shader(
                    Stage::MISS_KHR,
                    include_bytes!(concat!(env!("OUT_DIR"), "/miss.rmiss.spv")),
                ),
                shader(
                    Stage::CLOSEST_HIT_KHR,
                    include_bytes!(concat!(env!("OUT_DIR"), "/surface.rchit.spv")),
                ),
                shader(
                    Stage::INTERSECTION_KHR,
                    include_bytes!(concat!(env!("OUT_DIR"), "/sphere.rint.spv")),
                ),
            ];
            let none = vk::SHADER_UNUSED_KHR;
            let group = |ty, general, closest, intersection| {
                vk::RayTracingShaderGroupCreateInfoKHR::builder()
                    .ty(ty)
                    .general_shader(general)
                    .closest_hit_shader(closest)
                    .any_hit_shader(none)
                    .intersection_shader(intersection)
                    .build()
            };
            let groups = [
                group(Group::GENERAL, 0, none, none),
                group(Group::GENERAL, 1, none, none),
                group(Group::TRIANGLES_HIT_GROUP, none, 2, none),
                group(Group::PROCEDURAL_HIT_GROUP, none, 2, 3),
            ];
            let info = vk::RayTracingPipelineCreateInfoKHR::builder()
                .stages(&stages)
                .groups(&groups)
                .layout(layout)
                .max_pipeline_ray_recursion_depth(1)
                .build();
            let pipeline = gpu
                .rt
                .create_ray_tracing_pipelines(
                    vk::DeferredOperationKHR::null(),
                    vk::PipelineCache::null(),
                    &[info],
                    None,
                )
                .expect("Creating VK_KHR_ray_tracing_pipeline")[0];
            for stage in stages {
                d.destroy_shader_module(stage.module, None);
            }
            let (table, regions) = Self::table(gpu, pipeline);
            Self {
                device: d.clone(),
                descriptor_layout,
                pool,
                set,
                pipeline,
                layout,
                _table: table,
                regions,
            }
        }
    }

    // Pad each group record to the device's base alignment, which also
    // satisfies handle alignment. The two hit records share a single region.
    unsafe fn table(
        gpu: &Gpu,
        pipeline: vk::Pipeline,
    ) -> (Buffer, [vk::StridedDeviceAddressRegionKHR; 3]) {
        let size = gpu.props.shader_group_handle_size as usize;
        let align = gpu.props.shader_group_base_alignment as usize;
        let stride = size.div_ceil(align) * align;
        assert!(stride <= gpu.props.max_shader_group_stride as usize);
        let handles = gpu
            .rt
            .get_ray_tracing_shader_group_handles(pipeline, 0, 4, 4 * size)
            .unwrap();
        let mut data = vec![0u8; stride * 4];
        for (dst, src) in data.chunks_mut(stride).zip(handles.chunks_exact(size)) {
            dst[..size].copy_from_slice(src);
        }
        let table = gpu.upload(&data, vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR);
        assert_eq!(table.address % align as u64, 0);
        let region = |index: usize, count: usize| vk::StridedDeviceAddressRegionKHR {
            device_address: table.address + (stride * index) as u64,
            stride: stride as u64,
            size: (stride * count) as u64,
        };
        let regions = [region(0, 1), region(1, 1), region(2, 2)];
        (table, regions)
    }

    pub fn bind_film(&self, buffer: vk::Buffer, offset: u64, bytes: u64) {
        let info = [vk::DescriptorBufferInfo {
            buffer,
            offset,
            range: bytes,
        }];
        let write = vk::WriteDescriptorSet::builder()
            .dst_set(self.set)
            .dst_binding(2)
            .descriptor_type(Type::STORAGE_BUFFER)
            .buffer_info(&info)
            .build();
        unsafe {
            self.device.update_descriptor_sets(&[write], &[]);
        }
    }

    pub fn trace(&self, gpu: &Gpu, params: &Params, [width, height]: [u32; 2]) {
        let d = &self.device;
        let point = vk::PipelineBindPoint::RAY_TRACING_KHR;
        gpu.submit(|cmd| unsafe {
            // The previous frame copied the film to Vulkano's image. Keep
            // the accumulated values visible across submissions on this queue.
            let barrier = |src, dst| {
                vk::MemoryBarrier::builder()
                    .src_access_mask(src)
                    .dst_access_mask(dst)
                    .build()
            };
            let rt = vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR;
            let transfer = vk::PipelineStageFlags::TRANSFER;
            use vk::AccessFlags as A;
            d.cmd_pipeline_barrier(
                cmd,
                rt | transfer,
                rt,
                vk::DependencyFlags::empty(),
                &[barrier(
                    A::SHADER_WRITE | A::TRANSFER_READ,
                    A::SHADER_READ | A::SHADER_WRITE,
                )],
                &[],
                &[],
            );
            d.cmd_bind_pipeline(cmd, point, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[self.set], &[]);
            d.cmd_push_constants(
                cmd,
                self.layout,
                Stage::RAYGEN_KHR,
                0,
                bytemuck::bytes_of(params),
            );
            gpu.rt.cmd_trace_rays(
                cmd,
                &self.regions[0],
                &self.regions[1],
                &self.regions[2],
                &vk::StridedDeviceAddressRegionKHR::default(),
                width,
                height,
                1,
            );
            d.cmd_pipeline_barrier(
                cmd,
                rt,
                transfer,
                vk::DependencyFlags::empty(),
                &[barrier(A::SHADER_WRITE, A::TRANSFER_READ)],
                &[],
                &[],
            );
        });
    }
}
impl Drop for Program {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}
