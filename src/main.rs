mod vulkan;

use clap::Parser;
use std::error::Error;
use vulkan::VulkanWindow;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
struct Args {
    /// Exit after Vulkan successfully presents the first frame.
    #[arg(long)]
    smoke_test: bool,
}

struct App {
    args: Args,
    window: Option<VulkanWindow>,
    result: Result<()>,
}

impl App {
    fn open(event_loop: &ActiveEventLoop) -> Result<VulkanWindow> {
        let attributes = Window::default_attributes()
            .with_title("Vulkan Raytracer")
            .with_inner_size(LogicalSize::new(1280, 720))
            .with_visible(false);
        let window = VulkanWindow::new(event_loop.create_window(attributes)?)?;
        window.window().set_visible(true);
        window.window().request_redraw();
        Ok(window)
    }

    fn finish(&mut self, event_loop: &ActiveEventLoop, result: Result<()>) {
        self.result = result;
        event_loop.exit();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            match Self::open(event_loop) {
                Ok(window) => self.window = Some(window),
                Err(error) => self.finish(event_loop, Err(error)),
            }
        }
    }

    fn suspended(&mut self, _: &ActiveEventLoop) {
        self.window = None;
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(window) = &mut self.window else {
            return;
        };
        if id != window.window().id() {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed()
                    && event.logical_key == Key::Named(NamedKey::Escape) =>
            {
                event_loop.exit();
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                window.resize();
            }
            WindowEvent::RedrawRequested => match window.draw() {
                Ok(true) if self.args.smoke_test => self.finish(event_loop, Ok(())),
                Ok(_) => {}
                Err(error) => self.finish(event_loop, Err(error)),
            },
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    pretty_env_logger::init();
    let args = Args::parse();
    let mut app = App {
        result: if args.smoke_test {
            Err("Window closed before the first frame was presented".into())
        } else {
            Ok(())
        },
        args,
        window: None,
    };
    EventLoop::new()?.run_app(&mut app)?;
    app.result
}
