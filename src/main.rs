mod vulkan;

use std::error::Error;
use std::ffi::CStr;

use clap::Parser;
use winit::{
  application::ApplicationHandler,
  dpi::LogicalSize,
  event::WindowEvent,
  event_loop::{ActiveEventLoop, EventLoop},
  keyboard::NamedKey,
  window::{Window, WindowId},
};

use vulkan::VulkanWindow;

const APP_NAME: &CStr = c"Vulkan Raytracer";

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Command-line options for the windowed renderer.
#[derive(Parser)]
struct Args {
  /// Exit after Vulkan successfully presents the first frame.
  #[arg(long)]
  smoke_test: bool,
}

/// Keeps the exit result across window suspension and recreation.
struct App {
  args: Args,
  renderer: Option<VulkanWindow>,
  result: Result<()>,
}

impl App {
  fn open(event_loop: &ActiveEventLoop) -> Result<VulkanWindow> {
    let attributes = Window::default_attributes()
      .with_title(APP_NAME.to_str()?)
      .with_inner_size(LogicalSize::new(1280, 720))
      .with_visible(false);
    let window = event_loop.create_window(attributes)?;
    let renderer = VulkanWindow::new(window)?;
    renderer.window().set_visible(true);
    renderer.window().request_redraw();

    Ok(renderer)
  }

  fn finish(&mut self, event_loop: &ActiveEventLoop, result: Result<()>) {
    self.result = result;
    event_loop.exit();
  }
}

impl ApplicationHandler for App {
  fn resumed(&mut self, event_loop: &ActiveEventLoop) {
    if self.renderer.is_some() {
      return;
    }

    match Self::open(event_loop) {
      Ok(renderer) => self.renderer = Some(renderer),
      Err(error) => self.finish(event_loop, Err(error)),
    }
  }

  fn suspended(&mut self, _: &ActiveEventLoop) {
    self.renderer = None;
  }

  fn window_event(
    &mut self,
    event_loop: &ActiveEventLoop,
    id: WindowId,
    event: WindowEvent,
  ) {
    let Some(renderer) = &mut self.renderer else { return };
    if id != renderer.window().id() {
      return;
    }

    match event {
      WindowEvent::CloseRequested => event_loop.exit(),
      WindowEvent::KeyboardInput { event, .. } => {
        if event.state.is_pressed() && event.logical_key == NamedKey::Escape {
          event_loop.exit();
        }
      }
      WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
        renderer.resize();
      }
      WindowEvent::RedrawRequested => match renderer.draw() {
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
  let result = if args.smoke_test {
    Err("Window closed before the first frame was presented".into())
  } else {
    Ok(())
  };

  let mut app = App { args, renderer: None, result };
  EventLoop::new()?.run_app(&mut app)?;

  app.result
}
