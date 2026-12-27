//! WAV file I/O (no audio device needed).

use melstride_core::{AudioBuffer, MelstrideError};

use crate::resample::resample_linear;

const TARGET_RATE: u32 = 16_000;
/// Caps upsampling expansion at 2x.
const MIN_SAMPLE_RATE: u32 = 8_000;
const MAX_SAMPLE_RATE: u32 = 192_000;
/// Two hours at 16 kHz still fits in one runner PCM frame (512 MiB).
const MAX_DURATION_SECS: u64 = 2 * 60 * 60;
/// Highest rate allowed the full duration, which caps the source buffer.
const FULL_DURATION_RATE: u32 = 48_000;
/// Most frames reserved on the strength of the header alone (4 MiB).
const MAX_INITIAL_FRAMES: usize = 1 << 20;

/// Save an AudioBuffer to a WAV file (useful for debugging and testing).
pub fn save_wav(buffer: &AudioBuffer, path: &std::path::Path) -> Result<(), MelstrideError> {
    let spec = hound::WavSpec {
        channels: buffer.channels,
        sample_rate: buffer.sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| MelstrideError::Audio(format!("failed to create WAV file: {e}")))?;
    for &sample in &buffer.samples {
        writer
            .write_sample(sample)
            .map_err(|e| MelstrideError::Audio(format!("failed to write WAV sample: {e}")))?;
    }
    writer
        .finalize()
        .map_err(|e| MelstrideError::Audio(format!("failed to finalize WAV file: {e}")))?;
    Ok(())
}

/// Load a WAV file into an AudioBuffer (resampled to 16kHz mono).
pub fn load_wav(path: &std::path::Path) -> Result<AudioBuffer, MelstrideError> {
    let file = std::fs::File::open(path)
        .map_err(|e| MelstrideError::Audio(format!("failed to open WAV file: {e}")))?;
    decode_wav(std::io::BufReader::new(file))
}

/// Decode WAV bytes (8-192 kHz, any channel count, int or float PCM) into a
/// 16 kHz mono AudioBuffer.
///
/// Audio longer than two hours is rejected; above 48 kHz the limit shrinks in
/// proportion to the sample rate.
pub fn decode_wav<R: std::io::Read>(reader: R) -> Result<AudioBuffer, MelstrideError> {
    let reader = hound::WavReader::new(reader)
        .map_err(|e| MelstrideError::Audio(format!("not a valid WAV file: {e}")))?;
    let spec = reader.spec();
    let frames = reader.duration();
    check_limits(&spec, frames)?;

    let channels = usize::from(spec.channels);
    let mono = match spec.sample_format {
        hound::SampleFormat::Float => downmix(reader.into_samples::<f32>(), channels, frames)?,
        hound::SampleFormat::Int => {
            let inv_max = 1.0 / (1u32 << (spec.bits_per_sample - 1)) as f32;
            let samples = reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 * inv_max));
            downmix(samples, channels, frames)?
        }
    };
    let resampled = if spec.sample_rate == TARGET_RATE {
        mono
    } else {
        resample_linear(&mono, spec.sample_rate, TARGET_RATE)
    };
    Ok(AudioBuffer::new(resampled))
}

/// Reject headers whose decoded audio would be unreasonably large.
fn check_limits(spec: &hound::WavSpec, frames: u32) -> Result<(), MelstrideError> {
    let rate = spec.sample_rate;
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&rate) {
        return Err(MelstrideError::Audio(format!(
            "unsupported WAV sample rate: {rate} Hz (supported: {MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz)"
        )));
    }
    // An extensible header can claim any bit depth, and decoding shifts by it.
    if !(1..=32).contains(&spec.bits_per_sample) {
        return Err(MelstrideError::Audio(format!(
            "unsupported WAV bit depth: {}",
            spec.bits_per_sample
        )));
    }
    let max_frames = u64::from(rate.min(FULL_DURATION_RATE)) * MAX_DURATION_SECS;
    if u64::from(frames) > max_frames {
        return Err(MelstrideError::Audio(format!(
            "WAV audio is too long: maximum is {} seconds at {rate} Hz",
            max_frames / u64::from(rate)
        )));
    }
    Ok(())
}

/// Average interleaved channels while reading, so only mono audio accumulates.
fn downmix(
    samples: impl Iterator<Item = Result<f32, hound::Error>>,
    channels: usize,
    declared_frames: u32,
) -> Result<Vec<f32>, MelstrideError> {
    // The declared length is untrusted: past the initial reservation, the
    // buffer grows only as samples are actually read.
    let mut mono = Vec::with_capacity((declared_frames as usize).min(MAX_INITIAL_FRAMES));
    let mut sum = 0.0f32;
    let mut filled = 0;
    for sample in samples {
        sum += sample
            .map_err(|e| MelstrideError::Audio(format!("failed to read WAV samples: {e}")))?;
        filled += 1;
        if filled == channels {
            mono.push(sum / channels as f32);
            sum = 0.0;
            filled = 0;
        }
    }
    Ok(mono)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_resamples_stereo_int16_to_16k_mono() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut bytes, spec).unwrap();
        for _ in 0..8000 {
            w.write_sample(i16::MAX / 2).unwrap();
            w.write_sample(i16::MAX / 2).unwrap();
        }
        w.finalize().unwrap();
        let buf = decode_wav(std::io::Cursor::new(bytes.into_inner())).unwrap();
        assert!((buf.duration_secs() - 1.0).abs() < 0.01);
        assert!((buf.samples[100] - 0.5).abs() < 0.01);
        assert!(decode_wav(&b"not a wav"[..]).is_err());
    }

    /// Mono PCM header declaring `data_len` bytes, with no sample data.
    fn header(rate: u32, bits: u16, data_len: u32) -> Vec<u8> {
        let block = bits / 8;
        let mut out = b"RIFF\xFF\xFF\xFF\xFFWAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00".to_vec();
        out.extend(rate.to_le_bytes());
        out.extend((rate * u32::from(block)).to_le_bytes());
        out.extend(block.to_le_bytes());
        out.extend(bits.to_le_bytes());
        out.extend(b"data");
        out.extend(data_len.to_le_bytes());
        out
    }

    fn decode_error(bytes: &[u8]) -> String {
        decode_wav(bytes).unwrap_err().to_string()
    }

    #[test]
    fn hostile_headers_are_rejected() {
        for rate in [0, 1, MIN_SAMPLE_RATE - 1, MAX_SAMPLE_RATE + 1] {
            let err = decode_error(&header(rate, 16, 2));
            assert!(err.contains("sample rate"), "{rate}: {err}");
        }
        let err = decode_error(&header(16_000, 64, 8));
        assert!(err.contains("bit depth"), "{err}");
        let err = decode_error(&header(16_000, 16, u32::MAX - 1));
        assert!(err.contains("too long"), "{err}");
        // Within the limits, but the declared data is missing.
        let err = decode_error(&header(16_000, 16, 32_000));
        assert!(err.contains("failed to read"), "{err}");
    }

    #[test]
    fn duration_limit_is_exact_and_shrinks_above_48k() {
        for (rate, secs) in [(8_000, 7200), (48_000, 7200), (192_000, 1800)] {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            assert!(check_limits(&spec, rate * secs).is_ok(), "{rate}");
            assert!(check_limits(&spec, rate * secs + 1).is_err(), "{rate}");
        }
    }

    #[test]
    fn reservation_ignores_huge_declared_length() {
        let mono = downmix(std::iter::empty(), 1, u32::MAX).unwrap();
        assert!(mono.capacity() < 2 * MAX_INITIAL_FRAMES);
    }

    #[test]
    fn downmix_averages_each_frame() {
        let samples = [1.0, 0.0, 0.5, 0.0, 0.0, 0.75].map(Ok);
        let mono = downmix(samples.into_iter(), 3, 2).unwrap();
        assert_eq!(mono, [0.5, 0.25]);
    }
}
