//! Small raw Vulkan boundary for the KHR features absent from Vulkano 0.32.
//! Vulkano owns the instance, logical device and queue. All submissions here
//! complete before returning, so scratch buffers and descriptors can be reused.
use ash::{extensions::khr, vk};
use std::sync::Arc;
use vulkano::{device::Queue, VulkanObject};

pub(super) struct Gpu {
    pub device: ash::Device,
    pub accel: khr::AccelerationStructure,
    pub rt: khr::RayTracingPipeline,
    pub props: vk::PhysicalDeviceRayTracingPipelinePropertiesKHR,
    pub scratch_alignment: u64,
    memory: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pub queue: Arc<Queue>,
    _entry: ash::Entry,
}
impl Gpu {
    pub fn new(queue: Arc<Queue>) -> Self {
        // These ash dispatch tables borrow exactly the device used by the window.
        // The queue Arc keeps its parents alive for all raw calls.
        unsafe {
            let owner = queue.device();
            let entry = ash::Entry::load().unwrap();
            let instance = ash::Instance::load(entry.static_fn(), owner.instance().handle());
            let device = ash::Device::load(instance.fp_v1_0(), owner.handle());
            let physical = owner.physical_device().handle();
            let accel = khr::AccelerationStructure::new(&instance, &device);
            let rt = khr::RayTracingPipeline::new(&instance, &device);
            let props = khr::RayTracingPipeline::get_properties(&instance, physical);
            let scratch_alignment = khr::AccelerationStructure::get_properties(&instance, physical)
                .min_acceleration_structure_scratch_offset_alignment
                as u64;
            let memory = instance.get_physical_device_memory_properties(physical);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::builder()
                        .queue_family_index(queue.queue_family_index())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::builder()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            Self {
                device,
                accel,
                rt,
                props,
                scratch_alignment,
                memory,
                pool,
                cmd,
                fence,
                queue,
                _entry: entry,
            }
        }
    }

    pub fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
            let d = &self.device;
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::builder()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
            record(self.cmd);
            d.end_command_buffer(self.cmd).unwrap();
            let list = [self.cmd];
            let submit = vk::SubmitInfo::builder().command_buffers(&list).build();
            self.queue
                .with(|_| d.queue_submit(self.queue.handle(), &[submit], self.fence))
                .unwrap();
            d.wait_for_fences(&[self.fence], true, u64::MAX).unwrap();
            d.reset_fences(&[self.fence]).unwrap();
        }
    }

    pub fn upload<T: bytemuck::Pod>(&self, data: &[T], usage: vk::BufferUsageFlags) -> Buffer {
        let bytes = bytemuck::cast_slice::<T, u8>(data);
        self.buffer(bytes.len() as u64, usage, Some(bytes))
    }

    pub fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, initial: Option<&[u8]>) -> Buffer {
        unsafe {
            let d = &self.device;
            let info = vk::BufferCreateInfo::builder()
                .size(size)
                .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
            let handle = d.create_buffer(&info, None).unwrap();
            let requirements = d.get_buffer_memory_requirements(handle);
            let props = if initial.is_some() {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let index = (0..self.memory.memory_type_count)
                .find(|&i| {
                    requirements.memory_type_bits & (1 << i) != 0
                        && self.memory.memory_types[i as usize]
                            .property_flags
                            .contains(props)
                })
                .expect("No compatible Vulkan memory heap");
            let mut address_flags = vk::MemoryAllocateFlagsInfo::builder()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::builder()
                        .memory_type_index(index)
                        .allocation_size(requirements.size)
                        .push_next(&mut address_flags),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(handle, memory, 0).unwrap();
            if let Some(bytes) = initial {
                assert_eq!(size, bytes.len() as u64);
                let ptr = d
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                    .unwrap();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast(), bytes.len());
                d.unmap_memory(memory);
            }
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::builder().buffer(handle));
            Buffer {
                device: d.clone(),
                handle,
                memory,
                address,
            }
        }
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
        }
    }
}

pub(super) struct Buffer {
    device: ash::Device,
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    pub address: u64,
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.handle, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
