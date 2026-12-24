//! MP3 and FLAC decoding via symphonia (no audio device needed).

use std::io::{Cursor, ErrorKind};

use melstride_core::{AudioBuffer, MelstrideError};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_FLAC, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::io::MediaSourceStream;

use crate::resample::{mono_frames, resample_linear};

const TARGET_RATE: u32 = 16_000;
const MAX_DURATION_SECS: usize = 600;
/// Together with the duration limit, this caps the decoded mono buffer.
const MAX_SAMPLE_RATE: u32 = 192_000;

/// Decode MP3 or FLAC bytes into a 16 kHz mono AudioBuffer.
///
/// Streams that are corrupt, empty, longer than 600 seconds, or that change
/// sample rate midway are rejected. FLAC is also checked against its declared
/// length and MD5 when present. MP3 has no reliable equivalent, so an MP3 cut
/// short decodes up to its last complete frame.
pub fn decode_compressed(bytes: Vec<u8>) -> Result<AudioBuffer, MelstrideError> {
    decode_limited(bytes, MAX_DURATION_SECS)
}

fn decode_limited(bytes: Vec<u8>, max_secs: usize) -> Result<AudioBuffer, MelstrideError> {
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut format = symphonia::default::get_probe()
        .format(
            &Default::default(),
            stream,
            &symphonia::core::formats::FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &Default::default(),
        )
        .map_err(|e| MelstrideError::Audio(format!("not a valid MP3 or FLAC file: {e}")))?
        .format;
    let params = format
        .default_track()
        .ok_or_else(|| MelstrideError::Audio("no audio track found".into()))?
        .codec_params
        .clone();
    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions { verify: true })
        .map_err(|e| MelstrideError::Audio(format!("unsupported audio codec: {e}")))?;

    let mut mono: Vec<f32> = Vec::new();
    let mut scratch: Option<SampleBuffer<f32>> = None;
    let mut stream_rate = None;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            // Symphonia signals the normal end of a stream this way.
            Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => {
                return Err(MelstrideError::Audio(format!(
                    "failed to read audio packet: {e}"
                )));
            }
        };
        let decoded = decoder
            .decode(&packet)
            .map_err(|e| MelstrideError::Audio(format!("failed to decode audio: {e}")))?;
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }

        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if channels == 0 || !(1..=MAX_SAMPLE_RATE).contains(&spec.rate) {
            return Err(MelstrideError::Audio(format!(
                "unsupported audio layout: {channels} channels at {} Hz",
                spec.rate
            )));
        }
        if *stream_rate.get_or_insert(spec.rate) != spec.rate {
            return Err(MelstrideError::Audio(
                "sample rate changes mid-stream".into(),
            ));
        }
        if mono.len() + frames > spec.rate as usize * max_secs {
            return Err(MelstrideError::Audio(format!(
                "audio is longer than {max_secs} seconds"
            )));
        }

        // Downmix per packet so only mono audio accumulates.
        if scratch
            .as_ref()
            .is_none_or(|b| b.capacity() < frames * channels)
        {
            scratch = Some(SampleBuffer::new(frames as u64, spec));
        }
        let interleaved = scratch.as_mut().expect("scratch allocated above");
        interleaved.copy_interleaved_ref(decoded);
        if channels == 1 {
            mono.extend_from_slice(interleaved.samples());
        } else {
            mono.extend(mono_frames(interleaved.samples(), channels));
        }
    }

    let rate = stream_rate.ok_or_else(|| MelstrideError::Audio("file contains no audio".into()))?;
    // MP3 frame counts may be estimates, so only FLAC's is enforced.
    let wrong_length =
        params.codec == CODEC_TYPE_FLAC && params.n_frames.is_some_and(|n| n != mono.len() as u64);
    if wrong_length || decoder.finalize().verify_ok == Some(false) {
        return Err(MelstrideError::Audio(
            "audio is truncated or corrupt".into(),
        ));
    }

    let samples = if rate == TARGET_RATE {
        mono
    } else {
        resample_linear(&mono, rate, TARGET_RATE)
    };
    Ok(AudioBuffer::new(samples))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: u16 = 4096;

    fn crc8(data: &[u8]) -> u8 {
        data.iter().fold(0, |crc, &byte| {
            (0..8).fold(crc ^ byte, |c: u8, _| {
                (c << 1) ^ if c & 0x80 != 0 { 0x07 } else { 0 }
            })
        })
    }

    fn crc16(data: &[u8]) -> u16 {
        data.iter().fold(0, |crc, &byte| {
            (0..8).fold(crc ^ (u16::from(byte) << 8), |c: u16, _| {
                (c << 1) ^ if c & 0x8000 != 0 { 0x8005 } else { 0 }
            })
        })
    }

    /// Two uncompressed 8 kHz stereo blocks: left at 0.5, right silent.
    fn stereo_flac() -> Vec<u8> {
        let mut out = b"fLaC\x80\x00\x00\x22".to_vec();
        out.extend(BLOCK.to_be_bytes());
        out.extend(BLOCK.to_be_bytes());
        out.extend([0; 6]); // unknown min/max frame size
        let layout = (8000u64 << 44) | (1 << 41) | (15 << 36) | (2 * u64::from(BLOCK));
        out.extend(layout.to_be_bytes());
        out.extend([0; 16]); // no MD5
        for index in 0..2u8 {
            // Fixed 4096-sample blocks, 8 kHz, stereo, 16-bit.
            let mut frame = vec![0xFF, 0xF8, 0xC4, 0x18, index];
            frame.push(crc8(&frame));
            for sample in [16384i16, 0] {
                frame.push(0x02); // verbatim subframe
                for _ in 0..BLOCK {
                    frame.extend(sample.to_be_bytes());
                }
            }
            let crc = crc16(&frame);
            frame.extend(crc.to_be_bytes());
            out.extend(frame);
        }
        out
    }

    #[test]
    fn flac_is_downmixed_and_resampled() {
        let buf = decode_compressed(stereo_flac()).unwrap();
        assert_eq!(buf.sample_rate, 16000);
        assert_eq!(buf.channels, 1);
        assert_eq!(buf.samples.len(), 4 * usize::from(BLOCK));
        assert!(buf.samples.iter().all(|s| (s - 0.25).abs() < 1e-3));
    }

    #[test]
    fn mp3_decodes_to_16k_mono() {
        // Silent MPEG-1 Layer III frames: 128 kbit/s, 44.1 kHz, mono.
        let mut frame = vec![0u8; 417];
        frame[..4].copy_from_slice(&[0xFF, 0xFB, 0x90, 0xC0]);
        let buf = decode_compressed(frame.repeat(10)).unwrap();
        assert_eq!(buf.sample_rate, 16000);
        let expected = 10.0 * 1152.0 / 44100.0;
        let actual = buf.samples.len() as f64 / 16000.0;
        assert!((actual - expected).abs() < 0.06);
        assert!(buf.samples.iter().all(|s| s.abs() < 1e-3));
    }

    #[test]
    fn overlong_audio_is_rejected() {
        // The fixture lasts 1.024 seconds.
        assert!(decode_limited(stereo_flac(), 1).is_err());
        assert!(decode_limited(stereo_flac(), 2).is_ok());
    }

    #[test]
    fn bad_streams_are_rejected() {
        assert!(decode_compressed(Vec::new()).is_err());
        assert!(decode_compressed(b"not audio".to_vec()).is_err());
        let mut truncated = stereo_flac();
        truncated.truncate(truncated.len() - 100);
        assert!(decode_compressed(truncated).is_err());
    }
}
