use std::ops::Deref;

#[cfg(feature = "torch")]
use tch::{nn, Tensor};
use colored::Colorize;

use crate::game::{Game, PositionList};

pub struct Policy<G: Game<N>, const N: usize> {
    positions: PositionList<G::Position>,
    probabilities: Vec<f32>,
}

impl<G: Game<N>, const N: usize> IntoIterator for Policy<G, N> {
    type Item = (G::Position, f32);
    type IntoIter = std::vec::IntoIter<Self::Item>;

    fn into_iter(self) -> Self::IntoIter {
        self.positions
            .to_owned()
            .into_iter()
            .zip(self.probabilities)
            .collect::<Vec<_>>()
            .into_iter()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RawPolicy<const N: usize>([f32; N]);

impl<const N: usize> RawPolicy<{ N }> {
    pub fn new(arr: [f32; N]) -> Self {
        Self(arr)
    }

    pub fn mask_policy<G: Game<N>>(&self, game: &G) -> Policy<G, N> {
        let positions = game.valid_moves();
        let mut probabilities: Vec<f32> = positions
            .iter()
            .map(|p| self.0[Into::<usize>::into(*p)])
            .collect();
        let sum: f32 = probabilities.iter().sum();
        if sum > 0.0 {
            probabilities.iter_mut().for_each(|p| *p /= sum);
        } else {
            // The agent gave every legal move zero probability
            let uniform = 1.0 / probabilities.len() as f32;
            probabilities.fill(uniform);
        }
        Policy {
            positions,
            probabilities,
        }
    }

    #[cfg(feature = "torch")]
    pub fn to_tensor(&self, shape: &[i64]) -> Tensor {
        Tensor::from_slice(&self.0).reshape(shape)
    }

    pub fn format_to_print(&self) -> Vec<String> {
        self
            .to_vec()
            .iter()
            .map(|n| Self::colour_number(*n))
            .collect()
    }

    fn colour_number(number: f32) -> String {
        let mut s = String::new();
        if number == 1.0 {
            s = "1.0".to_string();
        } else {
            s = format!("{number:3.2}")[1..].to_string();
        }
        if number > 0.25 {
            s = s.red().to_string()
        } else if number > 0.005 {
            s = s.yellow().to_string()
        }
        s
    }
}

impl<const N: usize> Deref for RawPolicy<N> {
    type Target = [f32; N];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub trait Agent<G: Game<N>, const N: usize> {
    fn eval_game(&mut self, game: &G) -> (RawPolicy<N>, f32);
    #[cfg(feature = "torch")]
    fn eval_features(&mut self, features: &Tensor) -> (RawPolicy<N>, f32);

    /// Evaluates several games, in order. Agents that can do this in one go should
    /// override it, as search spends most of its time here.
    fn eval_games(&mut self, games: &[G]) -> Vec<(RawPolicy<N>, f32)> {
        games.iter().map(|game| self.eval_game(game)).collect()
    }
}

#[cfg(feature = "torch")]
pub trait NNAgent<G: Game<N>, const N:usize>: Agent<G, N> {
    fn new(vs: &nn::VarStore) -> Self;
    /// Returns (log policy, value in [-1, 1] for the player to move).
    fn forward(&self, xs: &Tensor, train: bool) -> (Tensor, Tensor);
}