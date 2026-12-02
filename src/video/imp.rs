//! Video inference element implementation for Edge Impulse models
//!
//! This module implements a GStreamer BaseTransform element that performs
//! machine learning inference on video frames using Edge Impulse models.
//! The element always passes the original frames through unchanged while
//! optionally performing inference when a model is loaded.
//!
//! # Video Processing Flow
//! 1. The element receives RGB video frames
//! 2. Input frames are copied directly to output (always)
//! 3. If a model is loaded, frames are also:
//!    - Mapped to raw RGB data
//!    - Resized to match model input requirements if needed (internal resize)
//!    - Converted to features based on model requirements (RGB or grayscale)
//!    - Processed through the Edge Impulse model
//!    - Results are scaled back to original resolution and emitted as GStreamer messages
//!
//! # Result Output Mechanisms
//! For object detection models, the element provides two mechanisms to consume results:
//!
//! 1. Bus Messages:
//!    - Sends element messages on the GStreamer bus using create_inference_message
//!    - Messages contain the raw JSON results and timing information
//!    - Useful for custom applications that want to process detection results
//!
//! 2. Video Frame Metadata (QC IM SDK Compatible):
//!    - Attaches VideoRegionOfInterestMeta to each video frame
//!    - Compatible with Qualcomm IM SDK `qtioverlay` element for automatic visualization
//!    - Each ROI includes the bounding box coordinates, label and confidence
//!    - QC IM SDK's `qtioverlay` element will automatically render these as boxes on the video
//!
//! This dual mechanism allows both custom applications and QC IM SDK
//! visualization tools to work with the detection results.
//!
//! # Properties
//! - `model-path`: Path to the Edge Impulse model file (.eim) - EIM mode only
//!   - When set, loads the model and begins inference
//!   - When unset, uses FFI mode (default)
//! - `debug`: Enable debug mode for FFI inference (FFI mode only)
//!
//! # Messages
//! The element emits "edge-impulse-inference-result" messages with:
//! - timestamp: Frame presentation timestamp
//! - type: "classification" or "object-detection" based on model type
//! - result: JSON string containing model output
//!
//! For classification models, result contains:
//! ```json
//! {
//!   "classification": [
//!     {"label": "class1", "value": 0.95},
//!     {"label": "class2", "value": 0.05}
//!   ]
//! }
//! ```
//!
//! For object detection models, result contains:
//! ```json
//! {
//!   "bounding_boxes": [
//!     {
//!       "label": "object1",
//!       "value": 0.95,
//!       "x": 100,
//!       "y": 100,
//!       "width": 50,
//!       "height": 50
//!     }
//!   ]
//! }
//! ```
//!
//! # Pipeline Examples
//! ```bash
//! # Basic webcam pipeline (FFI mode - default)
//! gst-launch-1.0 \
//!   avfvideosrc ! \
//!   queue max-size-buffers=2 leaky=downstream ! \
//!   videoconvert n-threads=4 ! \
//!   video/x-raw,format=RGB,width=1920,height=1080 ! \
//!   queue max-size-buffers=2 leaky=downstream ! \
//!   edgeimpulsevideoinfer ! \
//!   queue max-size-buffers=2 leaky=downstream ! \
//!   videoconvert n-threads=4 ! \
//!   autovideosink sync=false
//!
//! # EIM mode
//! gst-launch-1.0 \
//!   avfvideosrc ! \
//!   queue max-size-buffers=2 leaky=downstream ! \
//!   videoconvert n-threads=4 ! \
//!   video/x-raw,format=RGB,width=1920,height=1080 ! \
//!   queue max-size-buffers=2 leaky=downstream ! \
//!   edgeimpulsevideoinfer model-path=<model path> ! \
//!   queue max-size-buffers=2 leaky=downstream ! \
//!   videoconvert n-threads=4 ! \
//!   autovideosink sync=false
//! ```
//!
//! # Implementation Details
//!
//! ## Frame Processing
//! - Input frames must be in RGB format
//! - Each frame is copied directly to output buffer
//! - For inference, RGB data is converted to features based on model type:
//!
//!   RGB models (3 channels):
//!   ```text
//!   for each pixel:
//!     packed = (r << 16) | (g << 8) | b
//!     feature = packed as f32
//!   ```
//!
//!   Grayscale models (1 channel):
//!   ```text
//!   for each pixel:
//!     gray = 0.299*r + 0.587*g + 0.114*b
//!     packed = (gray << 16) | (gray << 8) | gray
//!     feature = packed as f32
//!   ```
//!
//! ## Model Types
//! The element supports two types of Edge Impulse models:
//!
//! 1. Classification models:
//!    - Process entire frame
//!    - Output class probabilities
//!    - Message type: "classification"
//!
//! 2. Object Detection models:
//!    - Detect and locate objects in frame
//!    - Output bounding boxes and class probabilities
//!    - Message type: "object-detection"
//!
//! ## Video Format Requirements
//! - Format must be RGB or GRAY8 (no other color formats supported)
//! - Width and height can be any size - the element will automatically resize to model requirements
//! - Frame rate is unrestricted
//! - Stride must be width * 3 for RGB or width * 1 for GRAY8 (no padding supported)
//!
//! ## Error Handling
//! The element handles errors gracefully:
//! - Model loading failures:
//!   - Logged as errors
//!   - Element continues in pass-through mode
//! - Buffer mapping errors:
//!   - Return GST_FLOW_ERROR
//!   - May cause pipeline to stop
//! - Inference errors:
//!   - Logged as errors
//!   - Emitted as error messages
//!   - Pipeline continues running
//!
//! ## Memory Management
//! - Input frames are copied once to output buffer
//! - Feature conversion uses temporary vectors
//! - Buffer mappings are dropped immediately after use
//! - No frame data is retained between transforms
//!
//! ## Performance Considerations
//! - Single frame copy operation
//! - Automatic internal resizing when input size differs from model requirements
//! - Feature conversion optimized for both RGB and grayscale
//! - Results are automatically scaled back to original resolution
//! - Inference runs in transform thread
//!
//! ## Pad Templates
//! ```text
//! SRC template: 'src'
//! Availability: Always
//! Capabilities:
//!   video/x-raw
//!     format: RGB
//!     width: [ 1, 2147483647 ]
//!     height: [ 1, 2147483647 ]
//!
//! SINK template: 'sink'
//! Availability: Always
//! Capabilities:
//!   video/x-raw
//!     format: RGB
//!     width: [ 1, 2147483647 ]
//!     height: [ 1, 2147483647 ]
//! ```
//!
//! ## Element Information
//! - Name: "edgeimpulsevideoinfer"
//! - Classification: Filter/Video/AI
//! - Description: "Runs video inference on Edge Impulse models (FFI default, EIM mode)"
//!
//! ## Debug Categories
//! The element uses the "edgeimpulsevideoinfer" debug category for logging.
//! Enable with:
//! ```bash
//! GST_DEBUG=edgeimpulsevideoinfer:4
//! ```
//!

// Include generated type names for variant-specific builds
include!(concat!(env!("OUT_DIR"), "/type_names.rs"));

use crate::resize::{self, ResizeMode, ResizeModeSetting, ResizeTransform};
use edge_impulse_runner::EdgeImpulseModel;
use gstreamer as gst;
use gstreamer::glib;
use gstreamer::prelude::*;
use gstreamer::subclass::prelude::*;
use gstreamer_base::subclass::prelude::*;
use gstreamer_base::subclass::BaseTransformMode;
use gstreamer_video as gst_video;
use gstreamer_video::{VideoFormat, VideoFrameRef, VideoInfo};
use image::{ImageBuffer, RgbImage};
use once_cell::sync::Lazy;
use std::sync::Mutex;
use std::time::Instant;

use super::meta::VideoRegionOfInterestMeta;
use super::VideoAnomalyMeta;
use super::VideoClassificationMeta;

static CAT: Lazy<gst::DebugCategory> = Lazy::new(|| {
    let variant = env!("PLUGIN_VARIANT");
    let name = if variant.is_empty() {
        "edgeimpulsevideoinfer".to_string()
    } else {
        format!("edgeimpulsevideoinfer_{}", variant)
    };
    gst::DebugCategory::new(
        &name,
        gst::DebugColorFlags::empty(),
        Some("Edge Impulse Video Inference"),
    )
});

#[derive(Debug)]
pub struct VideoState {
    /// The loaded Edge Impulse model instance
    pub model: Option<EdgeImpulseModel>,

    /// Width of the input frames (for video models)
    pub width: Option<u32>,

    /// Height of the input frames (for video models)
    pub height: Option<u32>,

    /// Format of the input frames
    pub format: Option<VideoFormat>,

    /// Negotiated layout of the input and output frames
    pub video_info: Option<(VideoInfo, VideoInfo)>,

    /// Resize mode setting (auto or explicit) used to fit input frames to the model input size
    pub resize_mode_setting: ResizeModeSetting,

    /// Debug mode flag for FFI mode (lazy initialization)
    #[cfg(feature = "ffi")]
    pub debug_enabled: bool,
}

impl Default for VideoState {
    fn default() -> Self {
        Self {
            model: None,
            width: None,
            height: None,
            format: None,
            video_info: None,
            resize_mode_setting: ResizeModeSetting::default(),
            #[cfg(feature = "ffi")]
            debug_enabled: false,
        }
    }
}

impl VideoState {}

/// Fast resize for simple cases (powers of 2 scaling)
fn fast_resize_rgb(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Option<Vec<u8>> {
    // Check if this is a simple power-of-2 downscaling
    let scale_x = src_width as f32 / dst_width as f32;
    let scale_y = src_height as f32 / dst_height as f32;

    // Only use fast path for exact power-of-2 scaling (2x, 4x, 8x, etc.)
    if scale_x == scale_y && scale_x == scale_x.round() && scale_x >= 2.0 {
        let scale = scale_x as u32;
        if src_width % scale == 0 && src_height % scale == 0 {
            let mut result = Vec::with_capacity((dst_width * dst_height * 3) as usize);

            for y in 0..dst_height {
                for x in 0..dst_width {
                    let src_x = x * scale;
                    let src_y = y * scale;
                    let src_idx = ((src_y * src_width + src_x) * 3) as usize;

                    // Copy RGB pixel
                    result.push(data[src_idx]); // R
                    result.push(data[src_idx + 1]); // G
                    result.push(data[src_idx + 2]); // B
                }
            }
            return Some(result);
        }
    }
    None
}

/// Helper function to resize RGB image data with optimized performance
fn resize_rgb_image(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    mode: ResizeMode,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    // FitLongest: preserve aspect ratio, then center on a zero-padded canvas.
    if mode == ResizeMode::FitLongest {
        let (scaled_w, scaled_h) =
            resize::fit_longest_dims(src_width, src_height, dst_width, dst_height);
        let img: RgbImage = ImageBuffer::from_raw(src_width, src_height, data.to_vec())
            .ok_or("Failed to create image buffer")?;
        let scaled = image::imageops::resize(
            &img,
            scaled_w,
            scaled_h,
            image::imageops::FilterType::Triangle,
        )
        .into_raw();
        return Ok(resize::pad_center(
            &scaled, scaled_w, scaled_h, dst_width, dst_height, 3,
        ));
    }

    // FitShortest: preserve aspect ratio to fill, then center-crop the overflow.
    if mode == ResizeMode::FitShortest {
        let (scaled_w, scaled_h) =
            resize::fit_shortest_dims(src_width, src_height, dst_width, dst_height);
        let img: RgbImage = ImageBuffer::from_raw(src_width, src_height, data.to_vec())
            .ok_or("Failed to create image buffer")?;
        let scaled = image::imageops::resize(
            &img,
            scaled_w,
            scaled_h,
            image::imageops::FilterType::Triangle,
        )
        .into_raw();
        return Ok(resize::crop_center(
            &scaled, scaled_w, scaled_h, dst_width, dst_height, 3,
        ));
    }

    // Try fast resize first for simple cases
    if let Some(result) = fast_resize_rgb(data, src_width, src_height, dst_width, dst_height) {
        return Ok(result);
    }

    // Choose filter type based on scaling ratio for optimal performance
    let filter_type = if (src_width as f32 / dst_width as f32) > 2.0
        || (src_height as f32 / dst_height as f32) > 2.0
    {
        // Large downscaling - use nearest neighbor for speed
        image::imageops::FilterType::Nearest
    } else if dst_width > src_width || dst_height > src_height {
        // Upscaling - use linear for better quality
        image::imageops::FilterType::Triangle
    } else {
        // Small downscaling - use linear for good balance
        image::imageops::FilterType::Triangle
    };

    // Create image buffer from input data (avoid unnecessary copy)
    let img: RgbImage = ImageBuffer::from_raw(src_width, src_height, data.to_vec())
        .ok_or("Failed to create image buffer")?;

    // Resize the image with optimized filter
    let resized = image::imageops::resize(&img, dst_width, dst_height, filter_type);

    // Convert back to bytes
    Ok(resized.into_raw())
}

/// Fast resize for grayscale images (powers of 2 scaling)
fn fast_resize_gray(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Option<Vec<u8>> {
    // Check if this is a simple power-of-2 downscaling
    let scale_x = src_width as f32 / dst_width as f32;
    let scale_y = src_height as f32 / dst_height as f32;

    // Only use fast path for exact power-of-2 scaling (2x, 4x, 8x, etc.)
    if scale_x == scale_y && scale_x == scale_x.round() && scale_x >= 2.0 {
        let scale = scale_x as u32;
        if src_width % scale == 0 && src_height % scale == 0 {
            let mut result = Vec::with_capacity((dst_width * dst_height) as usize);

            for y in 0..dst_height {
                for x in 0..dst_width {
                    let src_x = x * scale;
                    let src_y = y * scale;
                    let src_idx = (src_y * src_width + src_x) as usize;

                    // Copy grayscale pixel
                    result.push(data[src_idx]);
                }
            }
            return Some(result);
        }
    }
    None
}

/// Helper function to resize grayscale image data with optimized performance
fn resize_gray_image(
    data: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    mode: ResizeMode,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    // FitLongest: preserve aspect ratio, then center on a zero-padded canvas.
    if mode == ResizeMode::FitLongest {
        let (scaled_w, scaled_h) =
            resize::fit_longest_dims(src_width, src_height, dst_width, dst_height);
        let img =
            ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(src_width, src_height, data.to_vec())
                .ok_or("Failed to create grayscale image buffer")?;
        let scaled = image::imageops::resize(
            &img,
            scaled_w,
            scaled_h,
            image::imageops::FilterType::Triangle,
        )
        .into_raw();
        return Ok(resize::pad_center(
            &scaled, scaled_w, scaled_h, dst_width, dst_height, 1,
        ));
    }

    // FitShortest: preserve aspect ratio to fill, then center-crop the overflow.
    if mode == ResizeMode::FitShortest {
        let (scaled_w, scaled_h) =
            resize::fit_shortest_dims(src_width, src_height, dst_width, dst_height);
        let img =
            ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(src_width, src_height, data.to_vec())
                .ok_or("Failed to create grayscale image buffer")?;
        let scaled = image::imageops::resize(
            &img,
            scaled_w,
            scaled_h,
            image::imageops::FilterType::Triangle,
        )
        .into_raw();
        return Ok(resize::crop_center(
            &scaled, scaled_w, scaled_h, dst_width, dst_height, 1,
        ));
    }

    // Try fast resize first for simple cases
    if let Some(result) = fast_resize_gray(data, src_width, src_height, dst_width, dst_height) {
        return Ok(result);
    }

    // Choose filter type based on scaling ratio for optimal performance
    let filter_type = if (src_width as f32 / dst_width as f32) > 2.0
        || (src_height as f32 / dst_height as f32) > 2.0
    {
        // Large downscaling - use nearest neighbor for speed
        image::imageops::FilterType::Nearest
    } else if dst_width > src_width || dst_height > src_height {
        // Upscaling - use linear for better quality
        image::imageops::FilterType::Triangle
    } else {
        // Small downscaling - use linear for good balance
        image::imageops::FilterType::Triangle
    };

    // Create grayscale image buffer from input data
    let img =
        ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(src_width, src_height, data.to_vec())
            .ok_or("Failed to create grayscale image buffer")?;

    // Resize the image with optimized filter
    let resized = image::imageops::resize(&img, dst_width, dst_height, filter_type);

    // Convert back to bytes
    Ok(resized.into_raw())
}

/// Invert a model-space bounding box back to original-frame coordinates using the
/// same [`ResizeTransform`] that fitted the input, so all resize modes stay correct.
fn scale_bounding_box(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    transform: &ResizeTransform,
    original_width: u32,
    original_height: u32,
) -> (u32, u32, u32, u32) {
    let (x0, y0) = transform.inverse_point(x as f32, y as f32);
    let (x1, y1) = transform.inverse_point((x + width) as f32, (y + height) as f32);
    let clamp = |v: f32, max: u32| v.max(0.0).min(max as f32);
    let x0 = clamp(x0, original_width);
    let y0 = clamp(y0, original_height);
    let x1 = clamp(x1, original_width);
    let y1 = clamp(y1, original_height);
    (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32)
}

impl crate::common::DebugState for VideoState {
    fn set_debug(&mut self, enabled: bool) {
        #[cfg(feature = "ffi")]
        {
            self.debug_enabled = enabled;
        }
        #[cfg(not(feature = "ffi"))]
        {
            // No-op in non-FFI mode
            let _ = enabled;
        }
    }

    fn get_debug(&self) -> bool {
        #[cfg(feature = "ffi")]
        {
            self.debug_enabled
        }
        #[cfg(not(feature = "ffi"))]
        {
            false
        }
    }
}

/// EdgeImpulseVideoInfer element
///
/// This element performs ML inference on video frames using Edge Impulse models.
/// For object detection models, it provides two mechanisms to consume the results:
///
/// 1. Bus Messages:
///    - Sends element messages on the GStreamer bus using create_inference_message
///    - Messages contain the raw JSON results and timing information
///    - Useful for custom applications that want to process detection results
///
/// 2. Video Frame Metadata (QC IM SDK Compatible):
///    - Attaches VideoRegionOfInterestMeta to each video frame
///    - Compatible with Qualcomm IM SDK  element for automatic visualization
///    - Each ROI includes the bounding box coordinates, label and confidence
///    - QC IM SDK's qtioverlay element will automatically render these as boxes on the video
///
/// This dual mechanism allows both custom applications and QC IM SDK
/// visualization tools to work with the detection results.
#[derive(Default)]
pub struct EdgeImpulseVideoInfer {
    /// Shared state protected by a mutex for thread-safe access
    state: Mutex<VideoState>,
}

impl EdgeImpulseVideoInfer {
    /// Copy the input frame into the output buffer.
    ///
    /// The output buffer comes from the pool negotiated downstream, which can
    /// lay a frame out differently from the input: in a buffer larger than
    /// the frame, or with rows padded past the frame width and described by a
    /// `VideoMeta`. Copy plane by plane and row by row, following each
    /// buffer's own layout, instead of as one byte slice of equal length.
    fn copy_frame(
        &self,
        inbuf: &gst::BufferRef,
        outbuf: &mut gst::BufferRef,
    ) -> Result<(), gst::FlowError> {
        let Some((in_info, out_info)) = self.state.lock().unwrap().video_info.clone() else {
            gst::error!(CAT, imp = self, "Received a buffer before caps");
            return Err(gst::FlowError::NotNegotiated);
        };

        let input = VideoFrameRef::from_buffer_ref_readable(inbuf, &in_info).map_err(|_| {
            gst::error!(CAT, imp = self, "Failed to map input frame");
            gst::FlowError::Error
        })?;
        let mut out = VideoFrameRef::from_buffer_ref_writable(outbuf, &out_info).map_err(|_| {
            gst::error!(CAT, imp = self, "Failed to map output frame");
            gst::FlowError::Error
        })?;
        input.copy(&mut out).map_err(|_| {
            gst::error!(CAT, imp = self, "Failed to copy frame to output");
            gst::FlowError::Error
        })
    }
}

// This macro implements ObjectSubclassType and other required traits
#[glib::object_subclass]
impl ObjectSubclass for EdgeImpulseVideoInfer {
    const NAME: &'static str = VIDEO_INFER_TYPE_NAME;
    type Type = super::EdgeImpulseVideoInfer;
    type ParentType = gstreamer_base::BaseTransform;
}

impl ObjectImpl for EdgeImpulseVideoInfer {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: Lazy<Vec<glib::ParamSpec>> = Lazy::new(|| {
            let mut props = crate::common::create_common_properties();
            if !props.iter().any(|p| p.name() == "model-path-with-debug") {
                props.push(
                    glib::ParamSpecString::builder("model-path-with-debug")
                        .nick("Model Path With Debug")
                        .blurb("Path to Edge Impulse model file (debug mode enabled)")
                        .build(),
                );
            }
            props.push(
                glib::ParamSpecString::builder("resize-mode")
                    .nick("Resize Mode")
                    .blurb(
                        "How frames are fitted to the model input size: \
                         'auto' (default) uses the model's declared resize mode; \
                         'squash' stretches ignoring aspect ratio; \
                         'fit-longest' preserves aspect ratio and zero-pads; \
                         'fit-shortest' preserves aspect ratio and center-crops.",
                    )
                    .default_value(Some("auto"))
                    .mutable_ready()
                    .build(),
            );
            props
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        if pspec.name() == "resize-mode" {
            let mut state = self.state.lock().unwrap();
            state.resize_mode_setting =
                ResizeModeSetting::from_property(&value.get::<String>().unwrap_or_default());
            return;
        }
        {
            crate::common::set_common_property::<VideoState>(
                &self.state,
                id,
                value,
                pspec,
                &*self.obj(),
                &CAT,
            );
        }
    }

    fn property(&self, id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        if pspec.name() == "resize-mode" {
            let state = self.state.lock().unwrap();
            return state.resize_mode_setting.as_str().to_value();
        }
        {
            crate::common::get_common_property::<VideoState>(&self.state, id, pspec)
        }
    }
}

impl GstObjectImpl for EdgeImpulseVideoInfer {}

impl ElementImpl for EdgeImpulseVideoInfer {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: Lazy<gst::subclass::ElementMetadata> = Lazy::new(|| {
            gst::subclass::ElementMetadata::new(
                "Edge Impulse Video Inference",
                "Filter/Video/AI",
                "Runs video inference on Edge Impulse models (FFI default, EIM mode)",
                "Fernando Jiménez Moreno <fernando@edgeimpulse.com>",
            )
        });
        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: Lazy<Vec<gst::PadTemplate>> = Lazy::new(|| {
            let caps = gst::Caps::builder("video/x-raw")
                .field("format", gst::List::new(["RGB", "GRAY8"]))
                .field("width", gst::IntRange::new(1, i32::MAX))
                .field("height", gst::IntRange::new(1, i32::MAX))
                .build();

            vec![
                gst::PadTemplate::new(
                    "src",
                    gst::PadDirection::Src,
                    gst::PadPresence::Always,
                    &caps,
                )
                .unwrap(),
                gst::PadTemplate::new(
                    "sink",
                    gst::PadDirection::Sink,
                    gst::PadPresence::Always,
                    &caps,
                )
                .unwrap(),
            ]
        });
        PAD_TEMPLATES.as_ref()
    }
}

impl BaseTransformImpl for EdgeImpulseVideoInfer {
    /// Configure transform to never operate in-place
    const MODE: BaseTransformMode = BaseTransformMode::NeverInPlace;
    /// Allow pass-through when caps are unchanged
    const PASSTHROUGH_ON_SAME_CAPS: bool = false;
    /// Don't transform in-place even in passthrough mode
    const TRANSFORM_IP_ON_PASSTHROUGH: bool = false;

    // GStreamer's default transform_meta drops metas whose API type has tags
    // (e.g. VideoRegionOfInterestMeta with "video"/"size" tags). In multi-model
    // pipelines the upstream element's ROI metadata must survive through this
    // element's NeverInPlace transform so downstream overlays can draw them.
    fn transform_meta<'a>(
        &self,
        _outbuf: &mut gst::BufferRef,
        _meta: gst::MetaRef<'a, gst::Meta>,
        _inbuf: &'a gst::BufferRef,
    ) -> bool {
        true
    }

    /// Get the size of one unit for the given caps
    fn unit_size(&self, caps: &gst::Caps) -> Option<usize> {
        // Parse the caps into video info
        let info = match gst_video::VideoInfo::from_caps(caps) {
            Ok(info) => info,
            Err(_) => return None,
        };

        // Return the size of one video frame
        Some(info.size())
    }

    /// Process a single video frame
    ///
    /// This function is called for each frame in the video stream. It either:
    /// 1. Passes the frame through unchanged if no model is loaded
    /// 2. Performs inference on the frame if a model is loaded
    ///
    /// The original frame is always copied to the output to maintain the video
    /// stream, while inference results can be emitted as messages or signals.
    fn transform(
        &self,
        inbuf: &gst::Buffer,
        outbuf: &mut gst::BufferRef,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        // Copy before taking the model out of the state, so a failed copy
        // cannot drop it.
        self.copy_frame(inbuf, outbuf)?;

        // Get all state values upfront to minimize mutex lock time
        let (width, height, format, resize_mode_setting, model) = {
            let mut state = self.state.lock().unwrap();
            let width = state.width.unwrap_or(0);
            let height = state.height.unwrap_or(0);
            let format = state.format;
            let resize_mode_setting = state.resize_mode_setting;
            let model_exists = state.model.is_some();

            #[cfg(feature = "ffi")]
            {
                gst::debug!(
                    CAT,
                    obj = self.obj(),
                    "Transform called with current state: width={}, height={}, format={:?}, model_exists={}, debug_enabled={}",
                    width,
                    height,
                    format,
                    model_exists,
                    state.debug_enabled
                );
            }
            #[cfg(not(feature = "ffi"))]
            {
                gst::debug!(
                    CAT,
                    obj = self.obj(),
                    "Transform called with current state: width={}, height={}, format={:?}, model_exists={}, debug_enabled=false",
                    width,
                    height,
                    format,
                    model_exists
                );
            }

            // Try to get existing model first
            let model = if let Some(model) = state.model.take() {
                gst::debug!(CAT, obj = self.obj(), "Using existing model from state");
                Some(model)
            } else {
                // No model exists, try lazy initialization (FFI mode only)
                #[cfg(feature = "ffi")]
                {
                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "No model in state, attempting lazy FFI initialization (debug={})",
                        state.debug_enabled
                    );

                    let model_result = if state.debug_enabled {
                        gst::debug!(
                            CAT,
                            obj = self.obj(),
                            "Creating FFI model with debug enabled"
                        );
                        EdgeImpulseModel::new_with_debug(true)
                    } else {
                        gst::debug!(CAT, obj = self.obj(), "Creating FFI model without debug");
                        EdgeImpulseModel::new()
                    };

                    match model_result {
                        Ok(model) => {
                            gst::debug!(
                                CAT,
                                obj = self.obj(),
                                "Successfully created FFI model lazily (debug={})",
                                state.debug_enabled
                            );
                            Some(model)
                        }
                        Err(err) => {
                            gst::error!(
                                CAT,
                                obj = self.obj(),
                                "Failed to create FFI model lazily (debug={}): {}",
                                state.debug_enabled,
                                err
                            );
                            None
                        }
                    }
                }
                #[cfg(not(feature = "ffi"))]
                {
                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "FFI feature not enabled, cannot create model lazily"
                    );
                    None
                }
            };

            (width, height, format, resize_mode_setting, model)
        };

        // Map the input buffer for reading (keep it mapped for inference)
        let in_map = inbuf.map_readable().map_err(|_| {
            gst::error!(CAT, imp = self, "Failed to map input buffer readable");
            gst::FlowError::Error
        })?;

        if let Some(mut model) = model {
            gst::debug!(CAT, obj = self.obj(), "Model loaded, running inference");

            // Get all parameters upfront
            let params = match model.parameters() {
                Ok(p) => p,
                Err(e) => {
                    gst::error!(
                        CAT,
                        obj = self.obj(),
                        "Failed to get model parameters: {}",
                        e
                    );
                    // Put the model back in the state
                    let mut state = self.state.lock().unwrap();
                    state.model = Some(model);
                    return Err(gst::FlowError::Error);
                }
            };

            let model_width = params.image_input_width;
            let model_height = params.image_input_height;
            let channels = params.image_channel_count;
            let is_object_detection = params.model_type == "constrained_object_detection"
                || params.model_type == "object_detection"
                || params.model_type == "object-detection";
            let is_anomaly_detection = params.model_type == "anomaly_detection"
                || matches!(
                    params.has_anomaly,
                    edge_impulse_runner::types::RunnerHelloHasAnomaly::VisualGMM
                );

            // Resolve the effective resize mode: `auto` reads the model's declared
            // mode; an explicit property overrides it. `none`/unknown -> squash.
            let resize_mode = resize_mode_setting.resolve(&params.image_resize_mode);
            // Don't silently squash on unrecognized model metadata — warn so a
            // mis-declared/unknown mode is visible (bbox inversion would otherwise
            // be wrong with no signal).
            if resize_mode_setting == ResizeModeSetting::Auto
                && ResizeMode::try_from_property(&params.image_resize_mode).is_none()
            {
                gst::warning!(
                    CAT,
                    obj = self.obj(),
                    "Model declared unrecognized resize mode '{}'; falling back to '{}'. \
                     Set the resize-mode property explicitly if this is wrong.",
                    params.image_resize_mode,
                    resize_mode.as_str()
                );
            }
            gst::debug!(
                CAT,
                obj = self.obj(),
                "Resize mode: setting={}, model_declared='{}', effective={}",
                resize_mode_setting.as_str(),
                params.image_resize_mode,
                resize_mode.as_str()
            );

            gst::debug!(
                CAT,
                obj = self.obj(),
                "Model type detection: model_type='{}', is_object_detection={}, is_anomaly_detection={}",
                params.model_type,
                is_object_detection,
                is_anomaly_detection
            );

            // Add debug output for the condition branches
            if is_anomaly_detection {
                gst::debug!(CAT, obj = self.obj(), "Taking anomaly detection branch");
            } else if is_object_detection {
                gst::debug!(CAT, obj = self.obj(), "Taking object detection branch");
            } else {
                gst::debug!(CAT, obj = self.obj(), "Taking classification branch");
            }

            gst::debug!(
                CAT,
                obj = self.obj(),
                "Model parameters: width={}, height={}, channels={}, type={}, has_anomaly={:?}, has_object_tracking={}",
                model_width,
                model_height,
                channels,
                params.model_type,
                params.has_anomaly,
                params.has_object_tracking
            );

            // Model metadata available for debugging if needed
            // Input size: {model_width}x{model_height}
            // Model type: {params.model_type}
            // Has anomaly detection: {params.has_anomaly}
            // Has object tracking: {params.has_object_tracking}

            // Check if we need to resize the frame for the model
            let (frame_data, inference_width, inference_height, resize_time_ms) =
                if width != model_width || height != model_height {
                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "Frame size mismatch: input={}x{}, model requires={}x{}, resizing frame",
                        width,
                        height,
                        model_width,
                        model_height
                    );

                    // Time the resizing operation
                    let resize_start = Instant::now();
                    let resized_data = if format == Some(VideoFormat::Gray8) {
                        resize_gray_image(
                            &in_map,
                            width,
                            height,
                            model_width,
                            model_height,
                            resize_mode,
                        )
                        .map_err(|e| {
                            gst::error!(
                                CAT,
                                obj = self.obj(),
                                "Failed to resize grayscale frame: {}",
                                e
                            );
                            gst::FlowError::Error
                        })?
                    } else {
                        resize_rgb_image(
                            &in_map,
                            width,
                            height,
                            model_width,
                            model_height,
                            resize_mode,
                        )
                        .map_err(|e| {
                            gst::error!(CAT, obj = self.obj(), "Failed to resize RGB frame: {}", e);
                            gst::FlowError::Error
                        })?
                    };
                    let resize_duration = resize_start.elapsed();
                    let resize_time_ms = resize_duration.as_millis() as u32;

                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "Frame resizing completed in {}ms ({}x{} -> {}x{})",
                        resize_time_ms,
                        width,
                        height,
                        model_width,
                        model_height
                    );

                    (resized_data, model_width, model_height, resize_time_ms)
                } else {
                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "Frame size matches model requirements: {}x{}",
                        width,
                        height
                    );
                    (in_map.to_vec(), width, height, 0u32)
                };

            // Single source of truth for inverting detection boxes back to the
            // original frame — matches how the input was fitted above.
            let bbox_transform = ResizeTransform::for_mode(
                width,
                height,
                inference_width,
                inference_height,
                resize_mode,
            );

            // Pre-allocate features vector with exact capacity
            let pixel_count = (inference_width * inference_height) as usize;
            let mut features = Vec::with_capacity(pixel_count);

            // Optimized feature conversion - avoid redundant VideoFrameRef creation
            if format == Some(VideoFormat::Gray8) {
                // For grayscale images, create RGB values by repeating the grayscale value
                features.extend(frame_data.iter().map(|&pixel| {
                    // Create 24-bit RGB value: 0xRRGGBB where R=G=B=pixel
                    let feature = ((pixel as u32) << 16) | ((pixel as u32) << 8) | (pixel as u32);
                    feature as f32
                }));
            } else {
                // For RGB images, combine channels into 24-bit RGB values
                // Use chunks_exact for better performance and avoid bounds checking
                features.extend(frame_data.chunks_exact(3).map(|chunk| {
                    // Create 24-bit RGB value: 0xRRGGBB
                    let feature =
                        ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
                    feature as f32
                }));
            }

            // Run inference
            let start = std::time::Instant::now();
            let result = match model.infer(features, None) {
                Ok(result) => result,
                Err(e) => {
                    gst::error!(CAT, obj = self.obj(), "Inference failed: {}", e);
                    let s = crate::common::create_error_message(
                        "video",
                        inbuf.pts().unwrap_or(gst::ClockTime::ZERO),
                        e.to_string(),
                    );
                    let _ = self
                        .obj()
                        .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
                    // Put the model back in the state
                    let mut state = self.state.lock().unwrap();
                    state.model = Some(model);
                    return Err(gst::FlowError::Error);
                }
            };

            let elapsed = start.elapsed();

            // Convert result.result to serde_json::Value for normalization
            let mut result_value = serde_json::to_value(&result.result).unwrap();

            // Standardize classification output: always as object {label: value, ...}
            if let Some(classification) = result_value.get_mut("classification") {
                if classification.is_array() {
                    let mut map = serde_json::Map::new();
                    for entry in classification.as_array().unwrap() {
                        if let (Some(label), Some(value)) = (entry.get("label"), entry.get("value"))
                        {
                            if let (Some(label), Some(value)) = (label.as_str(), value.as_f64()) {
                                map.insert(label.to_string(), serde_json::Value::from(value));
                            }
                        }
                    }
                    *classification = serde_json::Value::Object(map);
                }
            }

            // Standardize object detection: always array of objects for bounding_boxes
            if let Some(bboxes) = result_value.get_mut("bounding_boxes") {
                if bboxes.is_object() {
                    // Convert object to array if needed
                    let mut arr = Vec::new();
                    for (_k, v) in bboxes.as_object().unwrap() {
                        arr.push(v.clone());
                    }
                    *bboxes = serde_json::Value::Array(arr);
                }
            }

            // Standardize visual anomaly detection grid: always array of objects
            if let Some(grid) = result_value.get_mut("visual_anomaly_grid") {
                if grid.is_object() {
                    let mut arr = Vec::new();
                    for (_k, v) in grid.as_object().unwrap() {
                        arr.push(v.clone());
                    }
                    *grid = serde_json::Value::Array(arr);
                }
            }

            // Convert to JSON string once and reuse
            let result_json = serde_json::to_string(&result_value).unwrap();
            gst::debug!(CAT, obj = self.obj(), "Inference result: {}", result_json);

            // Attach generic InferenceResultMeta (readable by edgeimpulsecontinueif
            // and other downstream elements regardless of inference type)
            {
                let inference_type = if result_value
                    .get("bounding_boxes")
                    .and_then(|b| b.as_array())
                    .map_or(false, |b| !b.is_empty())
                {
                    "object-detection"
                } else if result_value.get("visual_anomaly_grid").is_some() {
                    "anomaly-detection"
                } else {
                    "classification"
                };
                let mut ir_meta = crate::meta::InferenceResultMeta::add(outbuf);
                crate::meta::populate_from_result(&mut ir_meta, inference_type, &result_json);
            }

            // --- Handle visual anomaly detection metadata ---
            if let Some(grid) = result_value
                .get("visual_anomaly_grid")
                .and_then(|g| g.as_array())
            {
                if !grid.is_empty() {
                    // Create VideoAnomalyMeta for visual anomaly detection
                    let mut anomaly_meta = VideoAnomalyMeta::add(outbuf);

                    // Set anomaly values from the result
                    if let Some(anomaly) = result_value.get("anomaly").and_then(|a| a.as_f64()) {
                        anomaly_meta.set_anomaly(anomaly as f32);
                    }
                    if let Some(max) = result_value
                        .get("visual_anomaly_max")
                        .and_then(|m| m.as_f64())
                    {
                        anomaly_meta.set_visual_anomaly_max(max as f32);
                    }
                    if let Some(mean) = result_value
                        .get("visual_anomaly_mean")
                        .and_then(|m| m.as_f64())
                    {
                        anomaly_meta.set_visual_anomaly_mean(mean as f32);
                    }

                    // Convert grid cells to VideoRegionOfInterestMeta format
                    let mut grid_rois = Vec::new();
                    for cell in grid {
                        if let (
                            Some(x),
                            Some(y),
                            Some(cell_width),
                            Some(cell_height),
                            Some(score),
                        ) = (
                            cell["x"].as_u64(),
                            cell["y"].as_u64(),
                            cell["width"].as_u64(),
                            cell["height"].as_u64(),
                            cell["value"].as_f64(),
                        ) {
                            // Scale coordinates back to original resolution if frame was resized
                            let (scaled_x, scaled_y, scaled_width, scaled_height) =
                                if inference_width != width || inference_height != height {
                                    scale_bounding_box(
                                        x as u32,
                                        y as u32,
                                        cell_width as u32,
                                        cell_height as u32,
                                        &bbox_transform,
                                        width,
                                        height,
                                    )
                                } else {
                                    (x as u32, y as u32, cell_width as u32, cell_height as u32)
                                };

                            grid_rois.push(VideoRegionOfInterestMeta {
                                x: scaled_x,
                                y: scaled_y,
                                width: scaled_width,
                                height: scaled_height,
                                label: format!("{:.1}", score * 100.0), // Store score as label
                            });
                        }
                    }
                    anomaly_meta.set_visual_anomaly_grid(grid_rois);

                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "Added visual anomaly metadata: anomaly={:.1}%, max={:.1}%, mean={:.1}%, grid_cells={}",
                        anomaly_meta.anomaly() * 100.0,
                        anomaly_meta.visual_anomaly_max() * 100.0,
                        anomaly_meta.visual_anomaly_mean() * 100.0,
                        anomaly_meta.visual_anomaly_grid().len()
                    );

                    // Post inference message for visual anomaly detection
                    let s = crate::common::create_inference_message(
                        "video",
                        inbuf.pts().unwrap_or(gst::ClockTime::ZERO),
                        "visual-anomaly",
                        result_json.clone(),
                        elapsed.as_millis() as u32,
                        resize_time_ms,
                    );
                    let _ = self
                        .obj()
                        .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
                }
            }

            // --- Handle separate object_tracking field if present ---
            if let Some(tracking_boxes) = result_value
                .get("object_tracking")
                .and_then(|b| b.as_array())
            {
                if !tracking_boxes.is_empty() {
                    // Found object tracking field with {} objects
                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "Using object tracking results for ROI metadata: {} objects (smoothed coordinates)",
                        tracking_boxes.len()
                    );

                    for bbox in tracking_boxes {
                        if let (
                            Some(label),
                            Some(value),
                            Some(x),
                            Some(y),
                            Some(bbox_width),
                            Some(bbox_height),
                            Some(object_id),
                        ) = (
                            bbox["label"].as_str(),
                            bbox["value"].as_f64(),
                            bbox["x"].as_u64(),
                            bbox["y"].as_u64(),
                            bbox["width"].as_u64(),
                            bbox["height"].as_u64(),
                            bbox["object_id"].as_u64(),
                        ) {
                            // Scale coordinates back to original resolution if frame was resized
                            let (scaled_x, scaled_y, scaled_width, scaled_height) =
                                if inference_width != width || inference_height != height {
                                    scale_bounding_box(
                                        x as u32,
                                        y as u32,
                                        bbox_width as u32,
                                        bbox_height as u32,
                                        &bbox_transform,
                                        width,
                                        height,
                                    )
                                } else {
                                    (x as u32, y as u32, bbox_width as u32, bbox_height as u32)
                                };

                            let mut roi_meta = gst_video::VideoRegionOfInterestMeta::add(
                                outbuf,
                                label,
                                (scaled_x, scaled_y, scaled_width, scaled_height),
                            );
                            let s = gst::Structure::builder("detection")
                                .field("label", label)
                                .field("confidence", value)
                                .field("object_id", object_id)
                                .build();
                            roi_meta.add_param(s);

                            gst::debug!(
                                CAT,
                                obj = self.obj(),
                                "Added object tracking metadata: {} (ID: {}) at ({}, {}, {}, {})",
                                label,
                                object_id,
                                scaled_x,
                                scaled_y,
                                scaled_width,
                                scaled_height
                            );
                        }
                    }

                    let s = crate::common::create_inference_message(
                        "video",
                        inbuf.pts().unwrap_or(gst::ClockTime::ZERO),
                        "object-tracking",
                        result_json.clone(),
                        elapsed.as_millis() as u32,
                        resize_time_ms,
                    );
                    let _ = self
                        .obj()
                        .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
                }
            }

            // --- Unified result handling: prefer object_tracking over bounding_boxes if available ---
            // Use the already parsed result_value instead of parsing JSON again
            let has_object_tracking = result_value
                .get("object_tracking")
                .and_then(|b| b.as_array())
                .map_or(false, |arr| !arr.is_empty());

            if let Some(boxes) = result_value
                .get("bounding_boxes")
                .and_then(|b| b.as_array())
            {
                if !boxes.is_empty() && !has_object_tracking {
                    // Object detection branch - using raw bounding boxes (no object tracking available)
                    gst::debug!(
                        CAT,
                        obj = self.obj(),
                        "Using raw bounding boxes for ROI metadata (object tracking not available)"
                    );
                    for bbox in boxes {
                        if let (
                            Some(label),
                            Some(value),
                            Some(x),
                            Some(y),
                            Some(bbox_width),
                            Some(bbox_height),
                        ) = (
                            bbox["label"].as_str(),
                            bbox["value"].as_f64(),
                            bbox["x"].as_u64(),
                            bbox["y"].as_u64(),
                            bbox["width"].as_u64(),
                            bbox["height"].as_u64(),
                        ) {
                            // Scale coordinates back to original resolution if frame was resized
                            let (scaled_x, scaled_y, scaled_width, scaled_height) =
                                if inference_width != width || inference_height != height {
                                    scale_bounding_box(
                                        x as u32,
                                        y as u32,
                                        bbox_width as u32,
                                        bbox_height as u32,
                                        &bbox_transform,
                                        width,
                                        height,
                                    )
                                } else {
                                    (x as u32, y as u32, bbox_width as u32, bbox_height as u32)
                                };

                            let mut roi_meta = gst_video::VideoRegionOfInterestMeta::add(
                                outbuf,
                                label,
                                (scaled_x, scaled_y, scaled_width, scaled_height),
                            );
                            let mut detection_struct = gst::Structure::builder("detection")
                                .field("label", label)
                                .field("confidence", value);

                            // Add object_id if present (object tracking)
                            if let Some(object_id) = bbox["object_id"].as_u64() {
                                detection_struct = detection_struct.field("object_id", object_id);
                            }

                            let s = detection_struct.build();
                            roi_meta.add_param(s);
                        }
                    }
                    let s = crate::common::create_inference_message(
                        "video",
                        inbuf.pts().unwrap_or(gst::ClockTime::ZERO),
                        "object-detection",
                        result_json,
                        elapsed.as_millis() as u32,
                        resize_time_ms,
                    );
                    let _ = self
                        .obj()
                        .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
                } else {
                    // Classification fallback if bounding_boxes is empty
                    if let Some(classification) = result_value
                        .get("classification")
                        .and_then(|c| c.as_object())
                    {
                        let mut best_label = None;
                        let mut best_confidence = 0.0;
                        for (label, confidence) in classification {
                            if let Some(conf) = confidence.as_f64() {
                                if conf > best_confidence {
                                    best_confidence = conf;
                                    best_label = Some(label);
                                }
                            }
                        }
                        if let Some(label) = best_label {
                            let mut meta = VideoClassificationMeta::add(outbuf);
                            let s = gst::Structure::builder("classification")
                                .field("label", label)
                                .field("confidence", best_confidence)
                                .build();
                            meta.add_param(s);
                            gst::debug!(
                                CAT,
                                obj = self.obj(),
                                "Added classification metadata: label={}, confidence={}",
                                label,
                                best_confidence
                            );
                        }
                    }
                    let s = crate::common::create_inference_message(
                        "video",
                        inbuf.pts().unwrap_or(gst::ClockTime::ZERO),
                        "classification",
                        result_json,
                        elapsed.as_millis() as u32,
                        resize_time_ms,
                    );
                    let _ = self
                        .obj()
                        .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
                }
            } else {
                // No bounding_boxes field, treat as classification
                if let Some(classification) = result_value
                    .get("classification")
                    .and_then(|c| c.as_object())
                {
                    let mut best_label = None;
                    let mut best_confidence = 0.0;
                    for (label, confidence) in classification {
                        if let Some(conf) = confidence.as_f64() {
                            if conf > best_confidence {
                                best_confidence = conf;
                                best_label = Some(label);
                            }
                        }
                    }
                    if let Some(label) = best_label {
                        let mut meta = VideoClassificationMeta::add(outbuf);
                        let s = gst::Structure::builder("classification")
                            .field("label", label)
                            .field("confidence", best_confidence)
                            .build();
                        meta.add_param(s);
                        gst::debug!(
                            CAT,
                            obj = self.obj(),
                            "Added classification metadata: label={}, confidence={}",
                            label,
                            best_confidence
                        );
                    }
                }
                let s = crate::common::create_inference_message(
                    "video",
                    inbuf.pts().unwrap_or(gst::ClockTime::ZERO),
                    "classification",
                    result_json,
                    elapsed.as_millis() as u32,
                    resize_time_ms,
                );
                let _ = self
                    .obj()
                    .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
            }

            // Put the model back in the state
            let mut state = self.state.lock().unwrap();
            state.model = Some(model);
        } else {
            #[cfg(feature = "ffi")]
            {
                let debug_enabled = {
                    let state = self.state.lock().unwrap();
                    state.debug_enabled
                };
                gst::debug!(
                    CAT,
                    obj = self.obj(),
                    "No model loaded, skipping inference. FFI mode enabled with debug={}, lazy initialization may have failed",
                    debug_enabled
                );
            }
            #[cfg(not(feature = "ffi"))]
            {
                gst::debug!(
                    CAT,
                    obj = self.obj(),
                    "No model loaded, skipping inference. FFI mode not enabled, EIM mode requires model-path property"
                );
            }
        }

        // Drop the input mapping at the end
        drop(in_map);

        Ok(gst::FlowSuccess::Ok)
    }

    /// Handle caps (format) negotiation
    ///
    /// Stores the video dimensions from the negotiated caps for use during
    /// frame processing.
    fn set_caps(&self, incaps: &gst::Caps, outcaps: &gst::Caps) -> Result<(), gst::LoggableError> {
        gst::debug!(
            CAT,
            obj = self.obj(),
            "Set caps called with incaps: {:?}, outcaps: {:?}",
            incaps,
            outcaps
        );

        let mut state = self.state.lock().unwrap();

        // Parse input and output caps
        let in_info = VideoInfo::from_caps(incaps)
            .map_err(|_| gst::loggable_error!(CAT, "Failed to parse input caps"))?;
        let out_info = VideoInfo::from_caps(outcaps)
            .map_err(|_| gst::loggable_error!(CAT, "Failed to parse output caps"))?;

        gst::info!(
            CAT,
            obj = self.obj(),
            "Setting caps: width={}, height={}, format={:?}",
            in_info.width(),
            in_info.height(),
            in_info.format()
        );

        // Store dimensions and format
        state.width = Some(in_info.width());
        state.height = Some(in_info.height());
        state.format = Some(in_info.format());
        state.video_info = Some((in_info, out_info));

        Ok(())
    }

    /// Transform caps between pads
    ///
    /// Handles format negotiation between input and output pads.
    /// Currently maintains the same caps, optionally filtered.
    fn transform_caps(
        &self,
        direction: gst::PadDirection,
        caps: &gst::Caps,
        _filter: Option<&gst::Caps>,
    ) -> Option<gst::Caps> {
        gst::debug!(
            CAT,
            obj = self.obj(),
            "Transform caps called with direction {:?}",
            direction
        );
        Some(caps.clone())
    }
}

impl AsRef<Option<EdgeImpulseModel>> for VideoState {
    fn as_ref(&self) -> &Option<EdgeImpulseModel> {
        &self.model
    }
}

impl AsMut<Option<EdgeImpulseModel>> for VideoState {
    fn as_mut(&mut self) -> &mut Option<EdgeImpulseModel> {
        &mut self.model
    }
}

#[cfg(test)]
mod tests {
    use super::{resize_gray_image, resize_rgb_image, scale_bounding_box};
    use crate::resize::{ResizeMode, ResizeTransform};

    // A 4x4 solid-white source fitted into an 8x4 target must be aspect-preserved
    // and centered with black zero-padding on the left/right, NOT stretched.
    #[test]
    fn resize_rgb_fit_longest_pads_instead_of_squashing() {
        let src = vec![255u8; 4 * 4 * 3];
        let out =
            resize_rgb_image(&src, 4, 4, 8, 4, ResizeMode::FitLongest).expect("resize should work");
        assert_eq!(out.len(), 8 * 4 * 3);

        // Top-left corner is padding -> black.
        assert_eq!(&out[0..3], &[0, 0, 0], "left column must be black padding");
        // Centered content pixel (x=4, y=2) -> white.
        let center = ((2 * 8 + 4) * 3) as usize;
        assert_eq!(
            &out[center..center + 3],
            &[255, 255, 255],
            "centered content must stay white"
        );
    }

    #[test]
    fn resize_gray_fit_longest_pads_instead_of_squashing() {
        let src = vec![255u8; 4 * 4];
        let out = resize_gray_image(&src, 4, 4, 8, 4, ResizeMode::FitLongest)
            .expect("resize should work");
        assert_eq!(out.len(), 8 * 4);

        assert_eq!(out[0], 0, "left column must be black padding");
        let center = (2 * 8 + 4) as usize;
        assert_eq!(out[center], 255, "centered content must stay white");
    }

    #[test]
    fn resize_rgb_fit_shortest_crops_instead_of_squashing() {
        // 2x4 with the middle 2 rows white; fit-shortest to 2x2 (s=1.0) crops the
        // top/bottom rows -> all white. A squash would blend the black rows in.
        let mut src = vec![0u8; 2 * 4 * 3];
        for row in 1..3usize {
            for col in 0..2usize {
                let i = (row * 2 + col) * 3;
                src[i] = 255;
                src[i + 1] = 255;
                src[i + 2] = 255;
            }
        }
        let out = resize_rgb_image(&src, 2, 4, 2, 2, ResizeMode::FitShortest)
            .expect("resize should work");
        assert_eq!(out.len(), 2 * 2 * 3);
        assert!(out.iter().all(|&b| b == 255), "center rows fill the crop");
    }

    #[test]
    fn resize_gray_fit_shortest_crops_instead_of_squashing() {
        let mut src = vec![0u8; 2 * 4];
        src[2] = 200; // row1
        src[3] = 200;
        src[4] = 200; // row2
        src[5] = 200;
        let out = resize_gray_image(&src, 2, 4, 2, 2, ResizeMode::FitShortest)
            .expect("resize should work");
        assert_eq!(out, vec![200, 200, 200, 200]);
    }

    #[test]
    fn scale_bbox_squash_matches_axis_ratio() {
        let t = ResizeTransform::for_mode(200, 100, 100, 50, ResizeMode::Squash);
        // model box (10,10,20,20) -> orig (20,20,40,40)
        assert_eq!(
            scale_bounding_box(10, 10, 20, 20, &t, 200, 100),
            (20, 20, 40, 40)
        );
    }

    #[test]
    fn scale_bbox_fit_longest_removes_padding() {
        // orig 100x60 -> model 50x50 fit-longest: s=0.5, pad_y=10. A box spanning
        // the content band maps to the full original frame.
        let t = ResizeTransform::for_mode(100, 60, 50, 50, ResizeMode::FitLongest);
        assert_eq!(
            scale_bounding_box(0, 10, 50, 30, &t, 100, 60),
            (0, 0, 100, 60)
        );
    }

    #[test]
    fn scale_bbox_fit_shortest_adds_crop_offset() {
        // orig 100x50 -> model 50x50 fit-shortest: s=1.0, crop 25px each side.
        let t = ResizeTransform::for_mode(100, 50, 50, 50, ResizeMode::FitShortest);
        assert_eq!(
            scale_bounding_box(0, 0, 50, 50, &t, 100, 50),
            (25, 0, 50, 50)
        );
    }

    mod downstream_pool {
        use gstreamer as gst;
        use gstreamer::prelude::*;
        use gstreamer_app as gst_app;
        use gstreamer_video as gst_video;
        use gstreamer_video::prelude::*;

        const ELEMENT: &str = "eitestvideoinfer";
        const WIDTH: u32 = 4;
        const HEIGHT: u32 = 2;
        const FRAMES: u64 = 2;

        fn init() {
            static INIT: std::sync::Once = std::sync::Once::new();
            INIT.call_once(|| {
                gst::init().unwrap();
                gst::Element::register(
                    None,
                    ELEMENT,
                    gst::Rank::NONE,
                    crate::video::EdgeImpulseVideoInfer::static_type(),
                )
                .unwrap();
            });
        }

        /// How the element after the inference element answers its
        /// ALLOCATION query.
        #[derive(Clone, Copy)]
        enum Pool {
            /// No pool: the inference element allocates its own buffers.
            None,
            /// Buffers four bytes per pixel long for an RGB frame, without a
            /// `VideoMeta`, as reported in edgeimpulse/vis#267 (a 1920x1080
            /// RGB frame in a 1920x1080x4 buffer behind a compositor).
            Oversized,
            /// Buffers whose rows are padded past the frame width, described
            /// by a `VideoMeta`.
            PaddedRows,
        }

        /// An RGB frame whose bytes differ from each other and from frame to
        /// frame, so a misplaced row or a stale buffer shows up.
        fn frame(index: u64) -> Vec<u8> {
            (0..WIDTH * HEIGHT * 3)
                .map(|i| (i as u64 + 1 + index * 64) as u8)
                .collect()
        }

        fn downstream_pool(pool: Pool, caps: &gst::Caps) -> Option<(gst::BufferPool, u32)> {
            let info = gst_video::VideoInfo::from_caps(caps).unwrap();
            match pool {
                Pool::None => None,
                Pool::Oversized => {
                    let size = info.width() * info.height() * 4;
                    let pool = gst::BufferPool::new();
                    let mut config = pool.config();
                    config.set_params(Some(caps), size, 2, 0);
                    pool.set_config(config).unwrap();
                    Some((pool, size))
                }
                Pool::PaddedRows => {
                    let pool = gst_video::VideoBufferPool::new();
                    let mut config = pool.config();
                    config.set_params(Some(caps), info.size() as u32, 2, 0);
                    config.add_option(&gst_video::BUFFER_POOL_OPTION_VIDEO_META);
                    config.add_option(&gst_video::BUFFER_POOL_OPTION_VIDEO_ALIGNMENT);
                    config.set_video_alignment(&gst_video::VideoAlignment::new(
                        0,
                        0,
                        0,
                        4,
                        &[0; gst_video::VIDEO_MAX_PLANES],
                    ));
                    pool.set_config(config).unwrap();
                    let (_, size, _, _) = pool.config().params().unwrap();
                    Some((pool.upcast(), size))
                }
            }
        }

        struct Run {
            /// Each frame that reached the sink, row by row without padding.
            frames: Vec<Vec<u8>>,
            /// Stride of plane 0 of each frame that reached the sink.
            strides: Vec<i32>,
            errors: Vec<String>,
        }

        /// appsrc → videoinfer → appsink, where the appsink answers the
        /// ALLOCATION query with `pool`. No model is loaded: the element still
        /// copies each frame to its output buffer.
        fn run(pool: Pool) -> Run {
            init();
            let pipeline = gst::parse::launch(&format!(
                "appsrc name=src format=time \
                 caps=video/x-raw,format=RGB,width={WIDTH},height={HEIGHT},framerate=10/1 \
                 ! {ELEMENT} ! appsink name=out sync=false"
            ))
            .unwrap()
            .downcast::<gst::Pipeline>()
            .unwrap();
            let src = pipeline
                .by_name("src")
                .unwrap()
                .downcast::<gst_app::AppSrc>()
                .unwrap();
            let out = pipeline
                .by_name("out")
                .unwrap()
                .downcast::<gst_app::AppSink>()
                .unwrap();

            out.static_pad("sink").unwrap().add_probe(
                gst::PadProbeType::QUERY_DOWNSTREAM,
                move |_pad, info| {
                    let Some(query) = info.query_mut() else {
                        return gst::PadProbeReturn::Ok;
                    };
                    let gst::QueryViewMut::Allocation(allocation) = query.view_mut() else {
                        return gst::PadProbeReturn::Ok;
                    };
                    let caps = allocation.get().0.unwrap().to_owned();
                    if let Some((pool, size)) = downstream_pool(pool, &caps) {
                        allocation.add_allocation_pool(Some(&pool), size, 2, 0);
                    }
                    allocation.add_allocation_meta::<gst_video::VideoMeta>(None);
                    gst::PadProbeReturn::Handled
                },
            );

            pipeline.set_state(gst::State::Playing).unwrap();
            for i in 0..FRAMES {
                let mut buffer = gst::Buffer::from_mut_slice(frame(i));
                buffer
                    .get_mut()
                    .unwrap()
                    .set_pts(gst::ClockTime::from_mseconds(100 * (i + 1)));
                // A failed push means the element stopped the stream; the bus
                // carries the reason.
                if src.push_buffer(buffer).is_err() {
                    break;
                }
            }
            let _ = src.end_of_stream();

            let mut frames = Vec::new();
            let mut strides = Vec::new();
            while let Some(sample) = out.try_pull_sample(gst::ClockTime::from_seconds(5)) {
                let info = gst_video::VideoInfo::from_caps(sample.caps().unwrap()).unwrap();
                let frame = gst_video::VideoFrameRef::from_buffer_ref_readable(
                    sample.buffer().unwrap(),
                    &info,
                )
                .unwrap();
                let stride = frame.plane_stride()[0];
                let data = frame.plane_data(0).unwrap();
                let row = (WIDTH * 3) as usize;
                let mut pixels = Vec::new();
                for y in 0..HEIGHT as usize {
                    let start = y * stride as usize;
                    pixels.extend_from_slice(&data[start..start + row]);
                }
                frames.push(pixels);
                strides.push(stride);
            }

            let bus = pipeline.bus().unwrap();
            let mut errors = Vec::new();
            while let Some(msg) = bus.timed_pop(gst::ClockTime::from_mseconds(100)) {
                if let gst::MessageView::Error(e) = msg.view() {
                    errors.push(format!("{} ({:?})", e.error(), e.debug()));
                }
            }
            pipeline.set_state(gst::State::Null).unwrap();
            Run {
                frames,
                strides,
                errors,
            }
        }

        fn expected_frames() -> Vec<Vec<u8>> {
            (0..FRAMES).map(frame).collect()
        }

        #[test]
        fn copies_frames_into_its_own_buffers() {
            let run = run(Pool::None);

            assert!(run.errors.is_empty(), "{:?}", run.errors);
            assert_eq!(run.frames, expected_frames());
        }

        #[test]
        fn copies_frames_into_downstream_buffers_larger_than_the_frame() {
            let run = run(Pool::Oversized);

            assert!(run.errors.is_empty(), "{:?}", run.errors);
            assert_eq!(run.frames, expected_frames());
        }

        #[test]
        fn copies_frames_into_downstream_buffers_with_padded_rows() {
            let run = run(Pool::PaddedRows);

            assert!(run.errors.is_empty(), "{:?}", run.errors);
            // The rows reached the sink padded, so the frames went through
            // the downstream pool.
            assert!(
                run.strides.iter().all(|&s| s > (WIDTH * 3) as i32),
                "strides {:?}",
                run.strides
            );
            assert_eq!(run.frames, expected_frames());
        }
    }
}
