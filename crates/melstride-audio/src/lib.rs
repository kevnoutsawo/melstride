//! Audio decoding and normalization for inference.
mod resample;
mod wav;
pub use resample::{resample_linear, stereo_to_mono, to_mono};
pub use wav::{decode_wav, load_wav, save_wav};

#[cfg(feature = "formats")]
mod formats;
#[cfg(feature = "formats")]
pub use formats::decode_compressed;
