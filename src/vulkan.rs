use std::slice::from_ref;

use ash::{Entry, khr, prelude::VkResult, vk};
use winit::{
  dpi::PhysicalSize,
  raw_window_handle::{HasDisplayHandle, HasWindowHandle},
  window::Window,
};

use crate::{APP_NAME, Result};

const MAX_API_VERSION: u32 = vk::make_api_version(0, 1, 4, 0);
const PREFERRED_FORMAT: vk::Format = vk::Format::B8G8R8A8_SRGB;
const COMPOSITE_ALPHA_PRIORITY: [vk::CompositeAlphaFlagsKHR; 4] = [
  vk::CompositeAlphaFlagsKHR::OPAQUE,
  vk::CompositeAlphaFlagsKHR::INHERIT,
  vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
  vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
];
const CLEAR_STAGE: vk::PipelineStageFlags = vk::PipelineStageFlags::TRANSFER;
const CLEAR_COLOR: vk::ClearColorValue =
  vk::ClearColorValue { float32: [0.012, 0.022, 0.045, 1.0] };

/// Keeps the native window and Vulkan loader alive until surface teardown.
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

    unsafe {
      let entry = Entry::load()?;
      let loader =
        entry.try_enumerate_instance_version()?.unwrap_or(vk::API_VERSION_1_0);
      let app = vk::ApplicationInfo::default()
        .application_name(APP_NAME)
        .api_version(loader.min(MAX_API_VERSION));
      let info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(extensions);
      let instance = entry.create_instance(&info, None)?;
      let api = khr::surface::Instance::new(&entry, &instance);

      // Own the instance before surface creation so Drop also runs on failure.
      let mut surface =
        Self { entry, instance, api, handle: vk::SurfaceKHR::null(), window };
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
    let instance = &self.instance;
    let api = &self.api;

    unsafe {
      for gpu in instance.enumerate_physical_devices()? {
        let extensions = instance.enumerate_device_extension_properties(gpu)?;
        let missing_swapchain = !extensions
          .iter()
          .any(|ext| ext.extension_name_as_c_str() == Ok(khr::swapchain::NAME));
        if missing_swapchain {
          continue;
        }

        let families =
          instance.get_physical_device_queue_family_properties(gpu);
        for (index, family) in families.iter().enumerate() {
          if !family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
            continue;
          }

          let index = index as u32;
          let can_present =
            api.get_physical_device_surface_support(gpu, index, self.handle)?;
          if can_present {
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
    unsafe {
      self.api.destroy_surface(self.handle, None);
      self.instance.destroy_instance(None);
    }
  }
}

/// Renders on demand with one command buffer and one frame in flight.
pub(crate) struct VulkanWindow {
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
  /// Creates the device and defers swapchain creation until the first draw.
  pub(crate) fn new(window: Window) -> Result<Self> {
    let surface = Surface::new(window)?;
    let (gpu, family) = surface.graphics_queue()?;

    let properties =
      unsafe { surface.instance.get_physical_device_properties(gpu) };
    let title = window_title(&properties)?;
    surface.window.set_title(&title);
    log::info!("{title}");

    let device = {
      let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&[1.0])];
      let extensions = [khr::swapchain::NAME.as_ptr()];
      let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&extensions);

      unsafe { surface.instance.create_device(gpu, &info, None)? }
    };

    unsafe {
      // Null handles keep Drop valid even if setup fails halfway through.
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
      let device = &renderer.device;

      let pool =
        vk::CommandPoolCreateInfo::default().queue_family_index(family);
      renderer.pool = device.create_command_pool(&pool, None)?;

      let allocation = vk::CommandBufferAllocateInfo::default()
        .command_pool(renderer.pool)
        .command_buffer_count(1);
      renderer.command = device.allocate_command_buffers(&allocation)?[0];

      let semaphore = vk::SemaphoreCreateInfo::default();
      renderer.acquired = device.create_semaphore(&semaphore, None)?;

      Ok(renderer)
    }
  }

  /// Borrows the native window without detaching it from the Vulkan surface.
  pub(crate) fn window(&self) -> &Window {
    &self.surface.window
  }

  /// Requests a redraw with a fresh swapchain once the surface has a size.
  pub(crate) fn resize(&mut self) {
    self.needs_resize = true;
    self.window().request_redraw();
  }

  /// Returns true only when a frame has been presented.
  pub(crate) fn draw(&mut self) -> Result<bool> {
    let size = self.window().inner_size();
    if size.width == 0 || size.height == 0 {
      return Ok(false);
    }

    if self.needs_resize {
      self.recreate_swapchain()?;
      // The surface can still report a zero extent for a nonempty window.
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

  fn recreate_swapchain(&mut self) -> Result<()> {
    let api = &self.surface.api;
    let surface = self.surface.handle;

    unsafe {
      let caps =
        api.get_physical_device_surface_capabilities(self.gpu, surface)?;
      let formats =
        api.get_physical_device_surface_formats(self.gpu, surface)?;
      let size = self.window().inner_size();
      let settings = swapchain_info(&caps, &formats, size)?;
      let Some(info) = settings else { return Ok(()) };
      let info = info.surface(surface).old_swapchain(self.swapchain);

      self.device.device_wait_idle()?;
      let swapchain = self.api.create_swapchain(&info, None)?;
      self.api.destroy_swapchain(self.swapchain, None);
      self.swapchain = swapchain;
      self.images = self.api.get_swapchain_images(swapchain)?;
      self.needs_resize = false;

      let extent = info.image_extent;
      log::debug!("Swapchain ready at {}x{}", extent.width, extent.height);
    }

    Ok(())
  }

  fn present(&self) -> VkResult<bool> {
    unsafe {
      let (index, acquire_suboptimal) = self.api.acquire_next_image(
        self.swapchain,
        u64::MAX,
        self.acquired,
        vk::Fence::null(),
      )?;
      self.record_clear(self.images[index as usize])?;

      let submit = vk::SubmitInfo::default()
        .wait_semaphores(from_ref(&self.acquired))
        .wait_dst_stage_mask(&[CLEAR_STAGE])
        .command_buffers(from_ref(&self.command));
      self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
      // Finish the clear before presenting and reusing the pool and semaphore.
      // Rendering on demand leaves no second frame to overlap.
      self.device.queue_wait_idle(self.queue)?;

      self.window().pre_present_notify();
      let present = vk::PresentInfoKHR::default()
        .swapchains(from_ref(&self.swapchain))
        .image_indices(from_ref(&index));
      let present_suboptimal = self.api.queue_present(self.queue, &present)?;
      log::debug!("Presented image {index}");

      Ok(acquire_suboptimal || present_suboptimal)
    }
  }

  fn record_clear(&self, image: vk::Image) -> VkResult<()> {
    let cmd = self.command;
    let device = &self.device;

    unsafe {
      let reset = vk::CommandPoolResetFlags::empty();
      device.reset_command_pool(self.pool, reset)?;

      let begin = vk::CommandBufferBeginInfo::default();
      device.begin_command_buffer(cmd, &begin)?;

      let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
      let barrier = vk::ImageMemoryBarrier::default()
        .image(image)
        .subresource_range(range)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
      let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
      let to_clear = barrier
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(layout)
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
      let to_present = barrier
        .old_layout(layout)
        .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE);

      let transition = |destination, barrier| {
        device.cmd_pipeline_barrier(
          cmd,
          CLEAR_STAGE,
          destination,
          vk::DependencyFlags::empty(),
          &[],
          &[],
          &[barrier],
        );
      };

      transition(CLEAR_STAGE, to_clear);
      device.cmd_clear_color_image(cmd, image, layout, &CLEAR_COLOR, &[range]);
      transition(vk::PipelineStageFlags::BOTTOM_OF_PIPE, to_present);

      device.end_command_buffer(cmd)
    }
  }
}

impl Drop for VulkanWindow {
  fn drop(&mut self) {
    unsafe {
      // Best-effort sync before teardown. Drop cannot propagate device loss.
      let _ = self.device.device_wait_idle();
      self.device.destroy_semaphore(self.acquired, None);
      self.device.destroy_command_pool(self.pool, None);
      self.api.destroy_swapchain(self.swapchain, None);
      self.device.destroy_device(None);
    }
  }
}

fn window_title(properties: &vk::PhysicalDeviceProperties) -> Result<String> {
  let app = APP_NAME.to_str()?;
  let gpu = properties.device_name_as_c_str()?.to_string_lossy();
  let version = properties.api_version;
  let major = vk::api_version_major(version);
  let minor = vk::api_version_minor(version);
  let patch = vk::api_version_patch(version);

  Ok(format!("{app}  |  {gpu}  |  Vulkan {major}.{minor}.{patch}"))
}

fn swapchain_info(
  caps: &vk::SurfaceCapabilitiesKHR,
  formats: &[vk::SurfaceFormatKHR],
  size: PhysicalSize<u32>,
) -> Result<Option<vk::SwapchainCreateInfoKHR<'static>>> {
  let format = formats
    .iter()
    .find(|format| format.format == PREFERRED_FORMAT)
    .or(formats.first())
    .ok_or("No Vulkan surface formats available")?;

  let usage = vk::ImageUsageFlags::TRANSFER_DST;
  if !caps.supported_usage_flags.contains(usage) {
    let message =
      "The Vulkan surface does not support clearing swapchain images";
    return Err(message.into());
  }

  let Some(extent) = swapchain_extent(caps, size) else { return Ok(None) };
  let alpha = COMPOSITE_ALPHA_PRIORITY
    .into_iter()
    .find(|&mode| caps.supported_composite_alpha.contains(mode))
    .ok_or("No supported Vulkan composite alpha mode")?;

  let info = vk::SwapchainCreateInfoKHR::default()
    .min_image_count(caps.min_image_count)
    .image_format(format.format)
    .image_color_space(format.color_space)
    .image_extent(extent)
    .image_array_layers(1)
    .image_usage(usage)
    .pre_transform(caps.current_transform)
    .composite_alpha(alpha)
    .present_mode(vk::PresentModeKHR::FIFO)
    .clipped(true);

  Ok(Some(info))
}

fn swapchain_extent(
  caps: &vk::SurfaceCapabilitiesKHR,
  size: PhysicalSize<u32>,
) -> Option<vk::Extent2D> {
  // A variable extent lets the application choose within the device limits.
  let extent = if caps.current_extent.width == u32::MAX {
    let min = caps.min_image_extent;
    let max = caps.max_image_extent;
    let width = size.width.clamp(min.width, max.width);
    let height = size.height.clamp(min.height, max.height);

    vk::Extent2D { width, height }
  } else {
    caps.current_extent
  };

  (extent.width != 0 && extent.height != 0).then_some(extent)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn swapchain_prefers_srgb_and_opaque_over_fallbacks() -> Result<()> {
    let size = PhysicalSize::new(800, 600);
    let opaque = vk::CompositeAlphaFlagsKHR::OPAQUE;
    let inherit = vk::CompositeAlphaFlagsKHR::INHERIT;
    let caps = vk::SurfaceCapabilitiesKHR::default()
      .current_extent(vk::Extent2D { width: 800, height: 600 })
      .supported_usage_flags(vk::ImageUsageFlags::TRANSFER_DST);

    let fallback = vk::SurfaceFormatKHR::default()
      .format(vk::Format::R8G8B8A8_UNORM)
      .color_space(vk::ColorSpaceKHR::DISPLAY_P3_NONLINEAR_EXT);
    let format = vk::SurfaceFormatKHR::default();
    let other = format.format(vk::Format::B8G8R8A8_UNORM);
    let srgb = format.format(vk::Format::B8G8R8A8_SRGB);
    let formats = [fallback, other, srgb];

    let cases = [
      (&formats[..], opaque | inherit, srgb, opaque),
      (&formats[..2], inherit, fallback, inherit),
    ];

    for (available, modes, expected, alpha) in cases {
      let caps = caps.supported_composite_alpha(modes);
      let info = swapchain_info(&caps, available, size)?;
      let info = info.ok_or("missing swapchain")?;

      assert_eq!(info.image_format, expected.format);
      assert_eq!(info.image_color_space, expected.color_space);
      assert_eq!(info.composite_alpha, alpha);
    }

    Ok(())
  }

  #[test]
  fn fixed_surface_extent_takes_priority_over_window_size() {
    let extent = vk::Extent2D { width: 800, height: 600 };
    let caps = vk::SurfaceCapabilitiesKHR::default().current_extent(extent);
    let size = PhysicalSize::new(1280, 720);

    assert_eq!(swapchain_extent(&caps, size), Some(extent));
  }

  #[test]
  fn variable_surface_extent_respects_device_limits() {
    let caps = vk::SurfaceCapabilitiesKHR::default()
      .current_extent(vk::Extent2D { width: u32::MAX, height: u32::MAX })
      .min_image_extent(vk::Extent2D { width: 64, height: 64 })
      .max_image_extent(vk::Extent2D { width: 1920, height: 1080 });
    let size = PhysicalSize::new(32, 1440);
    let extent = vk::Extent2D { width: 64, height: 1080 };

    assert_eq!(swapchain_extent(&caps, size), Some(extent));
  }

  #[test]
  fn minimized_surface_defers_swapchain_creation() {
    let caps = vk::SurfaceCapabilitiesKHR::default();

    assert_eq!(swapchain_extent(&caps, PhysicalSize::new(800, 600)), None);
  }
}
