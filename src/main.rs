// Copyright (c) 2021 The vulkano developers
// Licensed under the Apache License, Version 2.0
// <LICENSE-APACHE or
// https://www.apache.org/licenses/LICENSE-2.0> or the MIT
// license <LICENSE-MIT or https://opensource.org/licenses/MIT>,
// at your option. All files in the project carrying such
// notice may not be copied, modified, or distributed except
// according to those terms.

use std::sync::Arc;

use crate::app::App;
use place_over_frame::RenderPassPlaceOverFrame;
use vulkano::command_buffer::allocator::StandardCommandBufferAllocator;
use vulkano::descriptor_set::allocator::StandardDescriptorSetAllocator;
use vulkano::image::ImageUsage;
use vulkano::memory::allocator::StandardMemoryAllocator;
use vulkano::swapchain::PresentMode;
use vulkano::sync::GpuFuture;
use vulkano_util::context::{VulkanoConfig, VulkanoContext};
use vulkano_util::renderer::VulkanoWindowRenderer;
use vulkano_util::window::{VulkanoWindows, WindowDescriptor};
use winit::{
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    platform::run_return::EventLoopExtRunReturn,
};

mod app;
mod snapshot;
const HDR: vulkano::format::Format = vulkano::format::Format::R32G32B32A32_SFLOAT;
mod pixels_draw_pipeline;
mod place_over_frame;
mod ray_pipeline;

/// Handle events and return `bool` if we should quit
fn handle_events(
    event_loop: &mut EventLoop<()>,
    renderer: &mut VulkanoWindowRenderer,
    app: &mut App,
) -> bool {
    let mut is_running = true;
    event_loop.run_return(|event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match &event {
            Event::WindowEvent { event, .. } => match event {
                WindowEvent::CloseRequested => is_running = false,
                WindowEvent::Resized(..) | WindowEvent::ScaleFactorChanged { .. } => {
                    app.reset_history();
                    renderer.resize()
                }
                _ => (),
            },
            Event::MainEventsCleared => *control_flow = ControlFlow::Exit,
            _ => (),
        }
        // Pass event for app to handle our inputs
        app.handle_input(&event);
    });
    is_running && app.is_running()
}

fn main() {
    let mut config = VulkanoConfig::default();
    config.device_extensions.khr_acceleration_structure = true;
    config.device_extensions.khr_ray_tracing_pipeline = true;
    config.device_extensions.khr_deferred_host_operations = true;
    config.device_features.acceleration_structure = true;
    config.device_features.ray_tracing_pipeline = true;
    config.device_features.buffer_device_address = true;
    let extensions = config.device_extensions;
    let features = config.device_features;
    config.device_filter_fn = Arc::new(move |gpu| {
        gpu.api_version() >= vulkano::Version::V1_2
            && gpu.supported_extensions().contains(&extensions)
            && gpu.supported_features().contains(&features)
    });
    eprintln!("Selecting Vulkan 1.2 GPU with KHR ray tracing and acceleration structures");
    let context = VulkanoContext::new(config);
    println!("GPU: {}", context.device_name());
    let mut args = std::env::args_os().skip(1);
    if let Some(path) = args.next() {
        if path != "--snapshot" {
            eprintln!("Usage: vulkan-raytracer [--snapshot FILE.png [view 1-4] [samples]]");
            std::process::exit(2);
        }
        let Some(file) = args.next() else {
            eprintln!("Specify a new PNG filename after --snapshot");
            std::process::exit(2);
        };
        let view = args
            .next()
            .map_or(Some(1), |v| v.to_str()?.parse::<u8>().ok());
        let samples = args
            .next()
            .map_or(Some(512), |n| n.to_str()?.parse::<u32>().ok());
        if let (Some(v @ 1..=4), Some(n @ 1..=65536), None) = (view, samples, args.next()) {
            snapshot::save(&context, file, v, n);
        } else {
            eprintln!("Expected view 1-4 and sample count 1-65536");
            std::process::exit(2);
        }
        return;
    }
    let mut event_loop = EventLoop::new();
    let mut windows = VulkanoWindows::default();
    let _id = windows.create_window(
        &event_loop,
        &context,
        &WindowDescriptor {
            title: "Vulkan hardware RT".to_string(),
            width: 1120.,
            height: 700.,
            present_mode: PresentMode::Fifo,
            ..Default::default()
        },
        |_| {},
    );

    let render_target_id = 0;
    let primary_window_renderer = windows.get_primary_renderer_mut().unwrap();
    primary_window_renderer.add_additional_image_view(
        render_target_id,
        HDR,
        ImageUsage {
            sampled: true,
            transfer_dst: true,
            ..ImageUsage::empty()
        },
    );

    let gfx_queue = context.graphics_queue();
    let mut app = App::new(gfx_queue.clone());

    let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(
        gfx_queue.device().clone(),
    ));
    let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
        gfx_queue.device().clone(),
        Default::default(),
    ));
    let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
        gfx_queue.device().clone(),
    ));

    let place_over_frame = RenderPassPlaceOverFrame::new(
        gfx_queue.clone(),
        &memory_allocator,
        command_buffer_allocator,
        descriptor_set_allocator,
        primary_window_renderer.swapchain_format(),
    );

    let mut tick = std::time::Instant::now();
    loop {
        if !handle_events(&mut event_loop, primary_window_renderer, &mut app) {
            break;
        }

        match primary_window_renderer.window_size() {
            [w, h] => {
                // Skip this frame when minimized
                if w == 0.0 || h == 0.0 {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    continue;
                }
            }
        }

        app.update_state_after_inputs(primary_window_renderer);
        // Once the preview has settled, wait for camera input or window changes.
        if app.settled()
            && primary_window_renderer.window().inner_size()
                == winit::dpi::PhysicalSize::<u32>::from(
                    primary_window_renderer.swapchain_image_size(),
                )
        {
            std::thread::sleep(std::time::Duration::from_millis(30));
            continue;
        }

        {
            // Acquire before retrieving the target, since resizing replaces the image.
            let before_pipeline_future = match primary_window_renderer.acquire() {
                Err(vulkano::swapchain::AcquireError::OutOfDate) => continue,
                Err(e) => {
                    println!("{}", e);
                    return;
                }
                Ok(future) => future,
            };

            let target = primary_window_renderer.get_additional_image_view(render_target_id);
            let after_trace = app.trace(target.clone(), 1).join(before_pipeline_future);
            // Render image over frame. Input previous future. Draw on swapchain image
            let command_buffer = place_over_frame
                .command_buffer(target, primary_window_renderer.swapchain_image_view());

            let after_renderpass_future = after_trace
                .then_execute(gfx_queue.clone(), command_buffer)
                .unwrap()
                .boxed();

            // Finish frame (which presents the view). Input last future. Wait for the future so resources are not in use
            // when we render
            primary_window_renderer.present(after_renderpass_future, true);
        }

        if tick.elapsed().as_millis() >= 250 || app.settled() {
            primary_window_renderer.window().set_title(&format!(
                "Vulkan hardware RT   |   {} spp   |   1-4 views   Drag to look   WASD to move   R to reset",
                app.accumulated_samples(),
            ));
            tick = std::time::Instant::now();
        }
    }
}
