use crate::{App, HDR};
use std::{ffi::OsString, fs::File, io::BufWriter};
use vulkano::{
    buffer::{BufferUsage, CpuAccessibleBuffer},
    command_buffer::{
        allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder, CommandBufferUsage,
        CopyImageToBufferInfo, PrimaryCommandBufferAbstract,
    },
    image::{ImageUsage, StorageImage},
    memory::allocator::StandardMemoryAllocator,
    sync::GpuFuture,
};
use vulkano_util::context::VulkanoContext;

// Match the preview's fitted ACES curve and sRGB display transfer.
fn display(x: f32) -> u8 {
    assert!(x.is_finite(), "Invalid radiance");
    let y = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0., 1.);
    let z = if y < 0.0031308 {
        12.92 * y
    } else {
        1.055 * y.powf(1. / 2.4) - 0.055
    };
    (255. * z).round() as u8
}

pub fn save(context: &VulkanoContext, path: OsString, view: u8, samples: u32) {
    let [width, height] = [1120u32, 700u32];

    let queue = context.graphics_queue();
    let allocator = StandardMemoryAllocator::new_default(queue.device().clone());
    let target = StorageImage::general_purpose_image_view(
        &allocator,
        queue.clone(),
        [width, height],
        HDR,
        ImageUsage {
            sampled: true,
            transfer_dst: true,
            transfer_src: true,
            ..ImageUsage::empty()
        },
    )
    .unwrap();
    let mut app = App::new(queue.clone());
    app.set_view(view);
    // Bound the duration of each dispatch while amortizing presentation copies.
    while app.accumulated_samples() < samples {
        let batch = (samples - app.accumulated_samples()).min(8);
        app.trace(target.clone(), batch)
            .then_signal_fence_and_flush()
            .unwrap()
            .wait(None)
            .unwrap();
    }
    let dst = CpuAccessibleBuffer::from_iter(
        &allocator,
        BufferUsage {
            transfer_dst: true,
            ..BufferUsage::empty()
        },
        true,
        (0..width * height).map(|_| [0f32; 4]),
    )
    .unwrap();
    let pool = StandardCommandBufferAllocator::new(queue.device().clone(), Default::default());
    let mut cb = AutoCommandBufferBuilder::primary(
        &pool,
        queue.queue_family_index(),
        CommandBufferUsage::OneTimeSubmit,
    )
    .unwrap();
    cb.copy_image_to_buffer(CopyImageToBufferInfo::image_buffer(
        target.image().clone(),
        dst.clone(),
    ))
    .unwrap();
    cb.build()
        .unwrap()
        .execute(queue.clone())
        .unwrap()
        .then_signal_fence_and_flush()
        .unwrap()
        .wait(None)
        .unwrap();
    let pixels = dst.read().unwrap();
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for row in pixels.chunks_exact(width as usize).rev() {
        for p in row {
            rgb.extend_from_slice(&[display(p[0]), display(p[1]), display(p[2])]);
        }
    }
    let mut encoder = png::Encoder::new(
        BufWriter::new(File::create_new(&path).expect("Choose a new output filename")),
        width,
        height,
    );
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&rgb).unwrap();
    writer.finish().unwrap();
    println!(
        "Rendered {width}x{height} at {} spp to {path:?}",
        app.accumulated_samples()
    );
}

#[cfg(test)]
mod tests {
    use super::display;
    #[test]
    fn display_curve_preserves_order_and_clips_highlights() {
        assert_eq!(display(0.), 0);
        assert_eq!(display(100.), 255);
        let levels = (0..=1000)
            .map(|i| display(i as f32 / 100.))
            .collect::<Vec<_>>();
        assert!(levels.windows(2).all(|x| x[0] <= x[1]));
    }
}
