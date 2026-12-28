#![feature(test)]
extern crate test;

mod board;
mod game;
mod policies;
mod small_board;

use game::XOGame;
use sigmazero::data::ReplayBufferTensorData;
use sigmazero::evaluate::evaluate_agents;
use sigmazero::learning::train_on_replay;
use sigmazero::policy::{Agent, NNAgent};
use sigmazero::{game::Game, mcts::self_play};
use std::path::Path;
use std::time::Instant;
use tch::nn::{self, OptimizerConfig};
use tch::Kind;

use policies::{RandomAgent, XONNAgent};

const TRAIN_DATA: &str = "random_games_train.ot";
const TEST_DATA: &str = "random_games_test.ot";

/// Plays games with the random agent and saves them, augmented, to `path`.
fn generate_new_games(path: &Path, n_games: usize) {
    let rng = rand::thread_rng();
    let mut agent = RandomAgent { rng };

    let replay = self_play(&mut agent, n_games, 800, false);
    let replay_augmented = replay.augmented();

    println!("Replay augmented from {} to {}", replay.len(), replay_augmented.len());

    let replay_data: ReplayBufferTensorData = replay_augmented.into();
    replay_data.save_to_file(path).unwrap();
}

fn load_or_generate(path: &str, n_games: usize, device: tch::Device) -> ReplayBufferTensorData {
    let path = Path::new(path);
    if !path.exists() {
        generate_new_games(path, n_games);
    }
    ReplayBufferTensorData::load_from_file(path, device).unwrap()
}

fn main() {
    let device = tch::Device::Cpu;

    // Train and test sets come from separate games, so positions from one game (and
    // their augmented copies) never end up on both sides.
    let train_data = load_or_generate(TRAIN_DATA, 800, device);
    let test_data = load_or_generate(TEST_DATA, 200, device);
    println!("Cuda available: {:?}", tch::Cuda::is_available());
    println!("Cudnn available: {}", tch::Cuda::cudnn_is_available());
    
    let batch_size = 32;
    let epochs = 100;
    let vs = nn::VarStore::new(device);
    train_on_replay::<XONNAgent, XOGame, 81>(&vs, &train_data, &test_data, batch_size, epochs);
    vs.save("model_0.ot".to_string()).expect("Save Failed");

    // evaluation
    let rng = rand::thread_rng();
    let mut agent1 = RandomAgent { rng };

    let mut vs = nn::VarStore::new(device);
    // Build the network first: load only fills variables that already exist
    let mut agent2 = XONNAgent::new(&vs);
    vs.load(&Path::new("./model_0.ot"))
        .expect("Model load failed");

    let evaluation_results = evaluate_agents(&mut agent1, &mut agent2, 40, 400, false);
    println!("{:?}", evaluation_results);
}

#[cfg(test)]
mod benchmarks {
    use crate::board::play_random_game;
    use test::Bencher;

    #[bench]
    fn bench_play_game(b: &mut Bencher) {
        b.iter(|| play_random_game());
    }
}

#[cfg(test)]
use sigmazero::{mcts::MCTS, policy::RawPolicy};

#[test]
fn test_model_save() {
    let device = tch::Device::Cpu;
    let game = XOGame::default();
    let vs1 = nn::VarStore::new(device);
    let mut agent1 = XONNAgent::new(&vs1);
    let eval1 = agent1.eval_game(&game);
    vs1.save("model_test.ot".to_string()).expect("Save Failed");

    let mut vs2 = nn::VarStore::new(device);
    let mut agent2 = XONNAgent::new(&vs2);
    vs2.load(&Path::new("./model_test.ot"))
        .expect("Model load failed");
    let eval2 = agent2.eval_game(&game);

    assert_eq!(eval1, eval2);
}

#[cfg(test)]
struct FixedValueAgent(f32);

#[cfg(test)]
impl Agent<XOGame, 81> for FixedValueAgent {
    fn eval_game(&mut self, _: &XOGame) -> (RawPolicy<81>, f32) {
        (RawPolicy::new([1.0; 81]), self.0)
    }

    fn eval_features(&mut self, _: &tch::Tensor) -> (RawPolicy<81>, f32) {
        (RawPolicy::new([1.0; 81]), self.0)
    }
}

#[test]
fn test_leaf_value_is_for_player_who_moved() {
    let mut agent = FixedValueAgent(0.5);
    let mut mcts = MCTS::<XOGame, _, 81>::from_root_game_state(XOGame::default(), &mut agent);
    let leaf = *mcts.select().last().unwrap();
    assert_eq!(mcts.expand(leaf), -0.5);
}

#[test]
fn test_value_depends_on_position() {
    let vs = nn::VarStore::new(tch::Device::Cpu);
    let mut agent = XONNAgent::new(&vs);
    let start = XOGame::default();
    let mut moved = start;
    moved.take_turn(&40.into()).unwrap();
    assert_ne!(agent.eval_game(&start).1, agent.eval_game(&moved).1);
}
