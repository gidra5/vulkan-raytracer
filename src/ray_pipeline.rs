//! KHR ray tracing on the same Vulkan device as the Vulkano presentation pass.
mod accel;
mod gpu;
mod program;
mod scene;

use std::sync::Arc;
use vulkano::{
    buffer::{BufferAccess, BufferUsage, DeviceLocalBuffer},
    command_buffer::{
        allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder, CommandBufferUsage,
        CopyBufferToImageInfo, PrimaryCommandBufferAbstract,
    },
    device::Queue,
    image::ImageAccess,
    memory::allocator::StandardMemoryAllocator,
    sync::GpuFuture,
    VulkanObject,
};
use vulkano_util::renderer::DeviceImageView;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    pub u_view: [[f32; 4]; 4],
    pub history: u32,
    pub samples: u32,
    pub depth: u32,
}

// Rust drops fields in order. Raw resources must be released before the queue.
pub struct RayPipeline {
    program: program::Program,
    _world: accel::World,
    film: Option<Arc<DeviceLocalBuffer<[[f32; 4]]>>>,
    dims: [u32; 2],
    memory: StandardMemoryAllocator,
    commands: StandardCommandBufferAllocator,
    gpu: gpu::Gpu,
}
impl RayPipeline {
    pub fn new(queue: Arc<Queue>) -> Self {
        let memory = StandardMemoryAllocator::new_default(queue.device().clone());
        let commands =
            StandardCommandBufferAllocator::new(queue.device().clone(), Default::default());
        let gpu = gpu::Gpu::new(queue);
        let world = accel::World::new(&gpu);
        let program = program::Program::new(&gpu, &world);
        println!(
            "VK_KHR_ray_tracing_pipeline | 14 triangles, 83 procedural spheres, 2 BLAS, 1 TLAS"
        );
        Self {
            program,
            _world: world,
            film: None,
            dims: [0, 0],
            memory,
            commands,
            gpu,
        }
    }
    pub fn trace(&mut self, image: DeviceImageView, mut params: Params) -> Box<dyn GpuFuture> {
        let dims = image.image().dimensions().width_height();
        let queue = &self.gpu.queue;
        if self.dims != dims {
            let pixels = u64::from(dims[0]) * u64::from(dims[1]);
            let film = DeviceLocalBuffer::<[[f32; 4]]>::array(
                &self.memory,
                pixels,
                BufferUsage {
                    storage_buffer: true,
                    transfer_src: true,
                    ..BufferUsage::empty()
                },
                [queue.queue_family_index()],
            )
            .unwrap();
            let raw = film.inner();
            self.program
                .bind_film(raw.buffer.handle(), raw.offset, pixels * 16);
            self.film = Some(film);
            self.dims = dims;
            params.history = 0;
        }
        self.program.trace(&self.gpu, &params, dims);
        // Use Vulkano for the layout transition and downstream presentation/capture.
        let mut cb = AutoCommandBufferBuilder::primary(
            &self.commands,
            queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();
        cb.copy_buffer_to_image(CopyBufferToImageInfo::buffer_image(
            self.film.as_ref().unwrap().clone(),
            image.image().clone(),
        ))
        .unwrap();
        cb.build()
            .unwrap()
            .execute(queue.clone())
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
            .boxed()
    }
}
