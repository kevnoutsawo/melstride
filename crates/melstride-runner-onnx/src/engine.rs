//! Silero's 16 kHz graph uses 64 samples of context and a recurrent state.
//! Keep tensors alive for the session and transfer a whole clip per IPC call.
use std::path::Path;

#[cfg(not(feature = "onnx"))]
pub struct Engine;

#[cfg(not(feature = "onnx"))]
impl Engine {
    pub fn load(_: &Path, _: &Path) -> Result<Self, String> {
        Err("Rebuild melstride-runner-onnx with --features onnx".into())
    }
    pub fn reset(&mut self) {}
    pub fn predict(&mut self, _: &[f32; 512]) -> Result<f32, String> {
        Err("ONNX support disabled".into())
    }
}

#[cfg(feature = "onnx")]
use ort::{session::Session, value::Tensor};

#[cfg(feature = "onnx")]
pub struct Engine {
    session: Session,
    input: Tensor<f32>,
    state: Tensor<f32>,
    rate: Tensor<i64>,
}

#[cfg(feature = "onnx")]
fn message(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[cfg(feature = "onnx")]
impl Engine {
    pub fn load(model: &Path, runtime: &Path) -> Result<Self, String> {
        if !runtime.is_absolute() || !runtime.is_file() || !model.is_absolute() || !model.is_file()
        {
            return Err("Expected absolute paths to runtime and model files".into());
        }
        if !ort::init_from(runtime)
            .map_err(message)?
            .with_telemetry(false)
            .commit()
        {
            return Err("ONNX Runtime was already initialized".into());
        }
        let session = Session::builder()
            .map_err(message)?
            .with_intra_threads(1)
            .map_err(message)?
            .with_intra_op_spinning(false)
            .map_err(message)?
            .commit_from_file(model)
            .map_err(message)?;
        if session
            .inputs()
            .iter()
            .map(|i| i.name())
            .ne(["input", "state", "sr"])
            || session
                .outputs()
                .iter()
                .map(|i| i.name())
                .ne(["output", "stateN"])
        {
            return Err(
                "Expected upstream Silero v6 graph with input, state, sr and output, stateN".into(),
            );
        }
        Ok(Self {
            session,
            input: Tensor::from_array(([1, 576], vec![0.0; 576])).map_err(message)?,
            state: Tensor::from_array(([2, 1, 128], vec![0.0; 256])).map_err(message)?,
            rate: Tensor::from_array((Vec::<usize>::new(), vec![16000i64])).map_err(message)?,
        })
    }

    pub fn reset(&mut self) {
        self.input.extract_tensor_mut().1.fill(0.);
        self.state.extract_tensor_mut().1.fill(0.);
    }

    pub fn predict(&mut self, frame: &[f32; 512]) -> Result<f32, String> {
        let (_, x) = self.input.extract_tensor_mut();
        x.copy_within(512..576, 0);
        x[64..].copy_from_slice(frame);
        let out = self
            .session
            .run(ort::inputs![&self.input, &self.state, &self.rate])
            .map_err(message)?;
        let (shape, scores) = out[0].try_extract_tensor::<f32>().map_err(message)?;
        let (dims, next) = out[1].try_extract_tensor::<f32>().map_err(message)?;
        if **shape != [1, 1] || **dims != [2, 1, 128] || !(0.0..=1.).contains(&scores[0]) {
            return Err("Invalid Silero output".into());
        }
        self.state.extract_tensor_mut().1.copy_from_slice(next);
        Ok(scores[0])
    }
}

#[cfg(all(test, feature = "onnx"))]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires MELSTRIDE_VAD_MODEL and MELSTRIDE_ORT_LIB"]
    fn real_graph_resets_between_clips() {
        let model = std::env::var_os("MELSTRIDE_VAD_MODEL").unwrap();
        let runtime = std::env::var_os("MELSTRIDE_ORT_LIB").unwrap();
        let mut engine = Engine::load(Path::new(&model), Path::new(&runtime)).unwrap();
        let baseline = engine.predict(&[0.; 512]).unwrap();
        assert!(baseline < 0.1);
        for n in 0..16 {
            let wave = std::array::from_fn(|i| ((i + 512 * n) as f32 * 0.08).sin() * 0.4);
            engine.predict(&wave).unwrap();
        }
        engine.reset();
        assert!((engine.predict(&[0.; 512]).unwrap() - baseline).abs() < 1e-6);
    }
}
