// Copyright (c) 2021 The vulkano developers
// Licensed under the Apache License, Version 2.0
// <LICENSE-APACHE or
// https://www.apache.org/licenses/LICENSE-2.0> or the MIT
// license <LICENSE-MIT or https://opensource.org/licenses/MIT>,
// at your option. All files in the project carrying such
// notice may not be copied, modified, or distributed except
// according to those terms.

use crate::ray_pipeline::cs;
use crate::ray_pipeline::RayPipeline;
use std::collections::HashSet;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;
use vulkano::command_buffer::allocator::StandardCommandBufferAllocator;
use vulkano::descriptor_set::allocator::StandardDescriptorSetAllocator;
use vulkano::device::Queue;
use vulkano::memory::allocator::StandardMemoryAllocator;
use vulkano::sync::GpuFuture;
use vulkano_util::renderer::{DeviceImageView, VulkanoWindowRenderer};
use winit::event::{
    ElementState, Event, MouseButton, MouseScrollDelta, VirtualKeyCode as Key, WindowEvent,
};

#[derive(Clone, Copy)]
struct Camera {
    position: [f32; 3],
    yaw: f32,
    pitch: f32,
    zoom: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: [0.1, 1.35, -5.95],
            yaw: 0.32,
            pitch: -0.29,
            zoom: 1.0,
        }
    }
}

impl Camera {
    fn preset(n: u8) -> Self {
        match n {
            2 => Self {
                position: [1.45, 2.45, -6.45],
                yaw: 0.14,
                pitch: -0.42,
                zoom: 1.0,
            },
            3 => Self {
                position: [10.25, 2.5, -5.6],
                yaw: -0.91,
                pitch: -0.35,
                zoom: 1.0,
            },
            4 => Self {
                position: [3.8, 2.45, 4.55],
                yaw: -2.93,
                pitch: -0.53,
                zoom: 1.0,
            },
            _ => Self::default(),
        }
    }

    fn matrix(self) -> [[f32; 4]; 4] {
        let (s, c) = self.yaw.sin_cos();
        let (v, h) = self.pitch.sin_cos();
        let [x, y, z] = self.position;
        [
            [c, 0., -s, 0.],
            [-s * v, h, -c * v, 0.],
            [s * h, v, c * h, 0.],
            [x, y, z, self.zoom],
        ]
    }
}

pub struct App {
    pipeline: RayPipeline,
    time: Instant,
    keys: HashSet<Key>,
    cursor: Option<[f32; 2]>,
    dragging: bool,
    toggle_full_screen: bool,
    camera: Camera,
    last_target:
        Option<std::sync::Weak<vulkano::image::view::ImageView<vulkano::image::StorageImage>>>,
    shader_data: cs::ty::Data,
}

impl App {
    pub fn new(gfx_queue: Arc<Queue>) -> App {
        let shader_data = cs::ty::Data {
            u_view: Camera::default().matrix(),
            t: 0.,
            dt: 0.,
            history: 0,
            b: 0,
            c: 0,
            d: 0,
            e: 0,
            f: 0,
            samples: 1,
            depth: 6,
            max_dist: 1e+6,
            min_dist: 1e-4,
            cameraFovAngle: (PI * 2. / 3.) as f32,
            paniniDistance: 1.,
            lensFocusDistance: 4.,
            circleOfConfusionRadius: 0.,
            exposure: 1.,
            ambience: 0.,
            scatter_t: 100.,
            scatter_bias: 1.,
            light_pos: [2., 6.89, 1.],
            light_color: [0xff as f32 / 255., 0xff as f32 / 255., 0xff as f32 / 255.],
            sphere_center: [-1., 0., 0.],
            plane_center: [0., -1., 0.],
            cylinder_center: [1., 0., 4.],
            _dummy0: [0; 4],
            _dummy1: [0; 4],
            _dummy2: [0; 4],
            _dummy3: [0; 4],
        };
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

        App {
            pipeline: RayPipeline::new(
                gfx_queue.clone(),
                memory_allocator.clone(),
                command_buffer_allocator.clone(),
                descriptor_set_allocator.clone(),
                shader_data,
            ),
            time: Instant::now(),
            keys: HashSet::new(),
            cursor: None,
            dragging: false,
            toggle_full_screen: false,
            camera: Camera::default(),
            last_target: None,
            shader_data,
        }
    }

    pub fn set_view(&mut self, view: u8) {
        self.camera = Camera::preset(view);
    }

    pub fn reset_history(&mut self) {
        self.shader_data.history = 0;
    }

    pub fn settled(&self) -> bool {
        self.samples() >= 2048 && self.camera.matrix() == self.shader_data.u_view
    }

    pub fn samples(&self) -> u32 {
        self.shader_data.history
    }

    pub fn compute(&mut self, image: DeviceImageView) -> Box<dyn GpuFuture> {
        let view = self.camera.matrix();
        // Swapchain recreation may replace an image even at the same resolution.
        let same_target = self
            .last_target
            .as_ref()
            .and_then(|w| w.upgrade())
            .is_some_and(|old| Arc::ptr_eq(&old, &image));
        if !same_target || view != self.shader_data.u_view {
            self.shader_data.history = 0;
        }
        self.last_target = Some(Arc::downgrade(&image));
        self.shader_data.u_view = view;
        self.pipeline.set_shader_data(self.shader_data);
        let submitted = self.pipeline.compute(image);
        self.shader_data.history += self.shader_data.samples;
        submitted
    }

    pub fn is_running(&self) -> bool {
        !self.keys.contains(&Key::Escape)
    }

    pub fn update_state_after_inputs(&mut self, renderer: &mut VulkanoWindowRenderer) {
        let delta = self.time.elapsed().as_secs_f32().min(0.05);
        self.time = Instant::now();
        let axis = |a, b| (self.keys.contains(&a) as i8 - self.keys.contains(&b) as i8) as f32;
        let right = axis(Key::D, Key::A);
        let front = axis(Key::W, Key::S);
        let up = axis(Key::Space, Key::LShift);
        let (s, c) = self.camera.yaw.sin_cos();
        let speed = 2.5 * delta;
        for (p, d) in
            self.camera
                .position
                .iter_mut()
                .zip([c * right + s * front, up, c * front - s * right])
        {
            *p += d * speed;
        }
        if std::mem::take(&mut self.toggle_full_screen) {
            let window = renderer.window();
            window.set_fullscreen(
                window
                    .fullscreen()
                    .is_none()
                    .then(|| winit::window::Fullscreen::Borderless(None)),
            );
        }
    }

    pub fn handle_input(&mut self, event: &Event<()>) {
        let Event::WindowEvent { event, .. } = event else {
            return;
        };
        match event {
            WindowEvent::Focused(false) => {
                self.keys.clear();
                self.dragging = false;
                self.cursor = None;
            }
            WindowEvent::KeyboardInput { input, .. } => {
                let Some(key) = input.virtual_keycode else {
                    return;
                };
                if input.state == ElementState::Released {
                    self.keys.remove(&key);
                } else if self.keys.insert(key) {
                    match key {
                        Key::F => self.toggle_full_screen = true,
                        Key::R | Key::Key1 => self.set_view(1),
                        Key::Key2 => self.set_view(2),
                        Key::Key3 => self.set_view(3),
                        Key::Key4 => self.set_view(4),
                        _ => (),
                    }
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => self.dragging = *state == ElementState::Pressed,
            WindowEvent::CursorMoved { position, .. } => {
                let [x, y] = [position.x as f32, position.y as f32];
                if let Some([old_x, old_y]) = self.cursor.replace([x, y]) {
                    if self.dragging {
                        let k = 0.003 / self.camera.zoom;
                        self.camera.yaw += (x - old_x) * k;
                        self.camera.pitch =
                            (self.camera.pitch - (y - old_y) * k).clamp(-1.55, 1.55);
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(d) => d.y as f32 / 100.,
                };
                self.camera.zoom = (self.camera.zoom * 1.1_f32.powf(lines)).clamp(0.55, 6.);
            }
            _ => (),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Camera;
    #[test]
    fn preset_rotations_have_orthonormal_columns() {
        for i in 1..=4 {
            let m = Camera::preset(i).matrix();
            for j in 0..3 {
                for k in 0..3 {
                    let dot: f32 = (0..3).map(|n| m[j][n] * m[k][n]).sum();
                    assert!((dot - (j == k) as u8 as f32).abs() < 0.00001);
                }
            }
        }
    }
}
