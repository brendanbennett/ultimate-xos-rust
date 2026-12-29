//! Runs the trained network without libtorch. The layers must match `XONNAgent` in
//! `ultimate-xos/src/policies.rs`, and the weights come from `export_weights.py`.

use sigmazero::policy::{Agent, RawPolicy};

use crate::game::XOGame;

const PLANES: usize = 6;
const CHANNELS: usize = 96;
const HIDDEN: usize = 512;
const OUT: usize = 81 + 1;

/// A fully connected layer. The weights are stored by input, so that inputs that are zero
/// (which is most of them, after a ReLU) can be skipped.
struct Linear {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    /// Takes PyTorch's layout, which stores the weights by output.
    fn read(numbers: &mut impl Iterator<Item = f32>, inputs: usize, outputs: usize) -> Self {
        let mut weights = vec![0.0; inputs * outputs];
        for output in 0..outputs {
            for input in 0..inputs {
                weights[input * outputs + output] = numbers.next().unwrap();
            }
        }
        Self {
            weights,
            bias: numbers.take(outputs).collect(),
        }
    }

    fn apply(&self, xs: &[f32]) -> Vec<f32> {
        let mut out = self.bias.clone();
        for (&x, weights) in xs.iter().zip(self.weights.chunks_exact(out.len())) {
            if x != 0.0 {
                out.iter_mut().zip(weights).for_each(|(o, w)| *o += x * w);
            }
        }
        out
    }
}

fn relu(mut xs: Vec<f32>) -> Vec<f32> {
    xs.iter_mut().for_each(|x| *x = x.max(0.0));
    xs
}

pub struct Network {
    /// The 3x3 convolution has stride 3, so it's a linear layer on each small board
    conv: Linear,
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
}

impl Network {
    /// Reads little-endian half-precision floats. None if there aren't the right number.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let layers = [
            (PLANES * 9, CHANNELS),
            (CHANNELS * 9, HIDDEN),
            (HIDDEN, HIDDEN),
            (HIDDEN, OUT),
        ];
        let expected: usize = layers.iter().map(|(i, o)| (i + 1) * o).sum();
        if bytes.len() != 2 * expected {
            return None;
        }
        let mut numbers = bytes
            .chunks_exact(2)
            .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]])));
        let [conv, fc1, fc2, fc3] = layers.map(|(i, o)| Linear::read(&mut numbers, i, o));
        Some(Self { conv, fc1, fc2, fc3 })
    }

    /// (policy, value in [-1, 1] for the player to move)
    pub fn evaluate(&self, features: &[f32]) -> ([f32; 81], f32) {
        let mut hidden = vec![0.0; CHANNELS * 9];
        for board in 0..9 {
            let (left, top) = (3 * (board % 3), 3 * (board / 3));
            let mut patch = [0.0; PLANES * 9];
            for (i, x) in patch.iter_mut().enumerate() {
                let (plane, row, column) = (i / 9, i / 3 % 3, i % 3);
                *x = features[plane * 81 + (top + row) * 9 + left + column];
            }
            for (channel, x) in self.conv.apply(&patch).into_iter().enumerate() {
                hidden[channel * 9 + board] = x;
            }
        }
        let out = self.fc1.apply(&relu(hidden));
        let out = self.fc2.apply(&relu(out));
        let out = self.fc3.apply(&relu(out));

        let mut policy: [f32; 81] = out[..81].try_into().unwrap();
        let max = policy.iter().copied().fold(f32::MIN, f32::max);
        policy.iter_mut().for_each(|p| *p = (*p - max).exp());
        let sum: f32 = policy.iter().sum();
        policy.iter_mut().for_each(|p| *p /= sum);
        (policy, out[81].tanh())
    }
}

impl Agent<XOGame, 81> for Network {
    fn eval_game(&mut self, game: &XOGame) -> (RawPolicy<81>, f32) {
        let mut features = Vec::with_capacity(PLANES * 81);
        game.write_features(&mut features);
        let (policy, value) = self.evaluate(&features);
        (RawPolicy::new(policy), value)
    }
}

/// The weights are finite, so infinities and NaNs aren't handled.
fn half_to_f32(half: u16) -> f32 {
    let sign = if half >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = (half >> 10 & 0x1f) as i32;
    let fraction = (half & 0x3ff) as f32 / 1024.0;
    if exponent == 0 {
        sign * fraction * 2f32.powi(-14)
    } else {
        sign * (1.0 + fraction) * 2f32.powi(exponent - 15)
    }
}

#[test]
fn test_half_to_f32() {
    for (half, expected) in [
        (0x0000, 0.0),
        (0x3c00, 1.0),
        (0xc000, -2.0),
        (0x3555, 0.333_251_95),
        (0x0001, 5.960_464_5e-8),
        (0x7bff, 65504.0),
    ] {
        assert_eq!(half_to_f32(half), expected);
    }
}
