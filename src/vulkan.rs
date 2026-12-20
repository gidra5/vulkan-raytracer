use crate::Result;
use ash::{Entry, khr, vk};
use winit::{
    raw_window_handle::{HasDisplayHandle, HasWindowHandle},
    window::Window,
};

// Keep the native handles and the dynamically loaded driver alive until surface teardown.
struct Surface {
    entry: Entry,
    instance: ash::Instance,
    api: khr::surface::Instance,
    handle: vk::SurfaceKHR,
    window: Window,
}

impl Surface {
    fn new(window: Window) -> Result<Self> {
        let display = window.display_handle()?.as_raw();
        let native = window.window_handle()?.as_raw();
        let extensions = ash_window::enumerate_required_extensions(display)?;

        // SAFETY: The extension pointers are static and both handles belong to this window.
        unsafe {
            let entry = Entry::load()?;
            let loader = entry
                .try_enumerate_instance_version()?
                .unwrap_or(vk::API_VERSION_1_0);
            let version = loader.min(vk::make_api_version(0, 1, 4, 0));
            let app = vk::ApplicationInfo::default()
                .application_name(c"Vulkan Raytracer")
                .api_version(version);
            let info = vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_extension_names(extensions);
            let instance = entry.create_instance(&info, None)?;
            let api = khr::surface::Instance::new(&entry, &instance);
            let mut surface = Self {
                entry,
                instance,
                api,
                handle: vk::SurfaceKHR::null(),
                window,
            };
            surface.handle = ash_window::create_surface(
                &surface.entry,
                &surface.instance,
                display,
                native,
                None,
            )?;
            Ok(surface)
        }
    }

    fn graphics_queue(&self) -> Result<(vk::PhysicalDevice, u32)> {
        // SAFETY: All devices and queue families come from the instance owning this surface.
        unsafe {
            for gpu in self.instance.enumerate_physical_devices()? {
                let extensions = self.instance.enumerate_device_extension_properties(gpu)?;
                if !extensions
                    .iter()
                    .any(|ext| ext.extension_name_as_c_str() == Ok(khr::swapchain::NAME))
                {
                    continue;
                }
                let families = self
                    .instance
                    .get_physical_device_queue_family_properties(gpu);
                for (i, family) in families.iter().enumerate() {
                    let index = i as u32;
                    if family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && self
                            .api
                            .get_physical_device_surface_support(gpu, index, self.handle)?
                    {
                        return Ok((gpu, index));
                    }
                }
            }
        }
        Err("No Vulkan graphics queue can present to this window".into())
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: All device resources have been released before the surface drops.
        unsafe {
            self.api.destroy_surface(self.handle, None);
            self.instance.destroy_instance(None);
        }
    }
}

pub struct VulkanWindow {
    surface: Surface,
    gpu: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    acquired: vk::Semaphore,
    api: khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    needs_resize: bool,
}

impl VulkanWindow {
    pub fn new(window: Window) -> Result<Self> {
        let surface = Surface::new(window)?;
        let (gpu, family) = surface.graphics_queue()?;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let extensions = [khr::swapchain::NAME.as_ptr()];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions);

        // SAFETY: The queue and pool share the presentation-capable family selected above.
        unsafe {
            let props = surface.instance.get_physical_device_properties(gpu);
            let name = props.device_name_as_c_str()?.to_string_lossy();
            let version = props.api_version;
            let title = format!(
                "Vulkan Raytracer  |  {name}  |  Vulkan {}.{}.{}",
                vk::api_version_major(version),
                vk::api_version_minor(version),
                vk::api_version_patch(version)
            );
            surface.window.set_title(&title);
            log::info!("{title}");

            let device = surface.instance.create_device(gpu, &info, None)?;
            let mut renderer = Self {
                queue: device.get_device_queue(family, 0),
                api: khr::swapchain::Device::new(&surface.instance, &device),
                surface,
                gpu,
                device,
                pool: vk::CommandPool::null(),
                command: vk::CommandBuffer::null(),
                acquired: vk::Semaphore::null(),
                swapchain: vk::SwapchainKHR::null(),
                images: Vec::new(),
                needs_resize: true,
            };
            renderer.pool = renderer.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )?;
            renderer.command = renderer.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(renderer.pool)
                    .command_buffer_count(1),
            )?[0];
            renderer.acquired = renderer
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
            Ok(renderer)
        }
    }

    pub fn window(&self) -> &Window {
        &self.surface.window
    }

    pub fn resize(&mut self) {
        self.needs_resize = true;
        self.window().request_redraw();
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        let surface = &self.surface;
        // SAFETY: The old swapchain stays live until all work using it has finished.
        unsafe {
            let caps = surface
                .api
                .get_physical_device_surface_capabilities(self.gpu, surface.handle)?;
            let formats = surface
                .api
                .get_physical_device_surface_formats(self.gpu, surface.handle)?;
            let format = formats
                .iter()
                .find(|f| f.format == vk::Format::B8G8R8A8_SRGB)
                .or(formats.first())
                .ok_or("No Vulkan surface formats available")?;
            if !caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_DST)
            {
                return Err("The Vulkan surface does not support clearing swapchain images".into());
            }
            let Some(extent) = swapchain_extent(&caps, self.window().inner_size()) else {
                return Ok(());
            };
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            ]
            .into_iter()
            .find(|&mode| caps.supported_composite_alpha.contains(mode))
            .ok_or("No supported Vulkan composite alpha mode")?;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(surface.handle)
                .min_image_count(caps.min_image_count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(vk::PresentModeKHR::FIFO)
                .clipped(true)
                .old_swapchain(self.swapchain);
            self.device.device_wait_idle()?;
            let new = self.api.create_swapchain(&info, None)?;
            self.api.destroy_swapchain(self.swapchain, None);
            self.swapchain = new;
            self.images = self.api.get_swapchain_images(new)?;
            self.needs_resize = false;
            log::debug!("Swapchain ready at {}x{}", extent.width, extent.height);
        }
        Ok(())
    }

    /// Returns true only when a frame has been presented.
    pub fn draw(&mut self) -> Result<bool> {
        let size = self.window().inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(false);
        }
        if self.needs_resize {
            self.recreate_swapchain()?;
            if self.needs_resize {
                return Ok(false);
            }
        }

        match self.present() {
            Ok(suboptimal) => {
                if suboptimal {
                    self.resize();
                }
                Ok(true)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.resize();
                Ok(false)
            }
            Err(error) => Err(error.into()),
        }
    }

    fn present(&self) -> ash::prelude::VkResult<bool> {
        let cmd = self.command;
        // SAFETY: Only one frame is recorded at a time. Wait for acquisition before
        // the transfer, and finish the clear before presenting and reusing the pool.
        unsafe {
            let (index, suboptimal) = self.api.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.acquired,
                vk::Fence::null(),
            )?;
            self.device
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            self.device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;

            let image = self.images[index as usize];
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let barrier = vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(range)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let transfer = vk::PipelineStageFlags::TRANSFER;
            let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            self.device.cmd_pipeline_barrier(
                cmd,
                transfer,
                transfer,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(layout)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
            );
            self.device.cmd_clear_color_image(
                cmd,
                image,
                layout,
                &vk::ClearColorValue {
                    float32: [0.012, 0.022, 0.045, 1.0],
                },
                &[range],
            );
            self.device.cmd_pipeline_barrier(
                cmd,
                transfer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier
                    .old_layout(layout)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
            );
            self.device.end_command_buffer(cmd)?;

            let submit = vk::SubmitInfo::default()
                .wait_semaphores(std::slice::from_ref(&self.acquired))
                .wait_dst_stage_mask(std::slice::from_ref(&transfer))
                .command_buffers(std::slice::from_ref(&cmd));
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())?;
            // This window renders on demand, so there is no second frame to overlap.
            self.device.queue_wait_idle(self.queue)?;
            self.window().pre_present_notify();
            let present = vk::PresentInfoKHR::default()
                .swapchains(std::slice::from_ref(&self.swapchain))
                .image_indices(std::slice::from_ref(&index));
            let present_suboptimal = self.api.queue_present(self.queue, &present)?;
            log::debug!("Presented image {index}");
            Ok(suboptimal || present_suboptimal)
        }
    }
}

impl Drop for VulkanWindow {
    fn drop(&mut self) {
        // SAFETY: Drop runs before the surface, window, instance and loader are released.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_semaphore(self.acquired, None);
            self.device.destroy_command_pool(self.pool, None);
            self.api.destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
        }
    }
}

fn swapchain_extent(
    caps: &vk::SurfaceCapabilitiesKHR,
    size: winit::dpi::PhysicalSize<u32>,
) -> Option<vk::Extent2D> {
    // A variable extent means the application chooses a size within the device limits.
    let extent = if caps.current_extent.width == u32::MAX {
        let min = caps.min_image_extent;
        let max = caps.max_image_extent;
        vk::Extent2D {
            width: size.width.clamp(min.width, max.width),
            height: size.height.clamp(min.height, max.height),
        }
    } else {
        caps.current_extent
    };
    (extent.width != 0 && extent.height != 0).then_some(extent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::dpi::PhysicalSize;

    #[test]
    fn fixed_surface_extent_takes_priority_over_window_size() {
        let extent = vk::Extent2D {
            width: 800,
            height: 600,
        };
        let caps = vk::SurfaceCapabilitiesKHR::default().current_extent(extent);
        assert_eq!(
            swapchain_extent(&caps, PhysicalSize::new(1280, 720)),
            Some(extent)
        );
    }

    #[test]
    fn variable_surface_extent_respects_device_limits() {
        let caps = vk::SurfaceCapabilitiesKHR::default()
            .current_extent(vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            })
            .min_image_extent(vk::Extent2D {
                width: 64,
                height: 64,
            })
            .max_image_extent(vk::Extent2D {
                width: 1920,
                height: 1080,
            });
        assert_eq!(
            swapchain_extent(&caps, PhysicalSize::new(32, 1440)),
            Some(vk::Extent2D {
                width: 64,
                height: 1080
            })
        );
    }

    #[test]
    fn minimized_surface_defers_swapchain_creation() {
        let caps = vk::SurfaceCapabilitiesKHR::default();
        assert_eq!(swapchain_extent(&caps, PhysicalSize::new(800, 600)), None);
    }
}
