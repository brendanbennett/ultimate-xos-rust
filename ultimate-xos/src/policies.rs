use std::path::Path;
use std::sync::PoisonError;

use crate::game::XOGame;
use rand::prelude::*;
use sigmazero::game::Game;
use sigmazero::policy::{self, Agent, NNAgent, RawPolicy};
use tch::{nn, Tensor};

pub struct RandomAgent<R: Rng> {
    pub rng: R,
}

impl<R: Rng> Agent<XOGame, 81> for RandomAgent<R> {
    fn eval_game(&mut self, _: &XOGame) -> (RawPolicy<81>, f32) {
        (
            RawPolicy::new([1.0; XOGame::MAX_ACTIONS]),
            (self.rng.gen::<f32>() - 0.5) * 0.2,
        )
    }

    fn eval_features(&mut self, _: &Tensor) -> (RawPolicy<81>, f32) {
        (
            RawPolicy::new([1.0; XOGame::MAX_ACTIONS]),
            (self.rng.gen::<f32>() - 0.5) * 0.2,
        )
    }
}

pub struct XONNAgent {
    conv1: nn::Conv2D,
    fc1: nn::Linear,
    fc2: nn::Linear,
    fc3: nn::Linear,
    device: tch::Device,
}

impl NNAgent<XOGame, 81> for XONNAgent {
    fn new(vs: &nn::VarStore) -> Self {
        const OUT_SIZE: i64 = 9 * 9 + 1;
        let root = &vs.root();
        let conv1 = nn::conv2d(root, XOGame::FEATURES_SHAPE[0], 96, 3, nn::ConvConfig {
            stride: 3, .. Default::default()
        });
        let fc1 = nn::linear(root, 96*9, 512, Default::default());
        let fc2 = nn::linear(root, 512, 512, Default::default());
        let fc3 = nn::linear(root, 512, OUT_SIZE, Default::default());
        Self { conv1, fc1, fc2, fc3, device: vs.device() }
    }

    fn forward(&self, xs: &Tensor, train: bool) -> (Tensor, Tensor) {
        let xs = xs
            .apply(&self.conv1)
            .relu()
            .flat_view()
            .dropout(0.2, train)
            .apply(&self.fc1)
            .relu()
            .dropout(0.2, train)
            .apply(&self.fc2)
            .relu()
            .dropout(0.2, train)
            .apply(&self.fc3);

        let mut ts = xs.split_with_sizes(&[81, 1], -1);
        let value = ts.pop().unwrap().tanh();
        let log_policy = ts.pop().unwrap().log_softmax(-1, tch::Kind::Float);
        (log_policy, value)
    }
}

impl Agent<XOGame, 81> for XONNAgent {
    fn eval_game(&mut self, game: &XOGame) -> (RawPolicy<81>, f32) {
        let features = game.features().to_device(self.device);
        self.eval_features(&features)
    }

    fn eval_features(&mut self, features: &Tensor) -> (RawPolicy<81>, f32) {
        self.eval_batch(&features.unsqueeze(0)).remove(0) // Reshape into a singleton batch
    }

    fn eval_games(&mut self, games: &[XOGame]) -> Vec<(RawPolicy<81>, f32)> {
        let mut features = Vec::with_capacity(games.len() * XOGame::FEATURES_SIZE as usize);
        for game in games {
            game.write_features(&mut features);
        }
        let features = Tensor::from_slice(&features)
            .reshape([&[games.len() as i64], XOGame::FEATURES_SHAPE].concat())
            .to_device(self.device);
        self.eval_batch(&features)
    }
}

impl XONNAgent {
    fn eval_batch(&self, features: &Tensor) -> Vec<(RawPolicy<81>, f32)> {
        let (log_policy, value) = self.forward(features, false);
        let policies = Vec::<f32>::try_from(log_policy.exp().flatten(0, -1))
            .expect("Policy conversion from tensor to vec failed!");
        let values = Vec::<f32>::try_from(value.flatten(0, -1))
            .expect("Value conversion from tensor to vec failed!");
        policies
            .chunks_exact(81)
            .map(|policy| RawPolicy::new(policy.try_into().unwrap()))
            .zip(values)
            .collect()
    }
}
