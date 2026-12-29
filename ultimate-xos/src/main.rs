#![feature(test)]
extern crate test;

mod board;
mod game;
mod play;
mod policies;
mod small_board;
mod wandb;

use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

use rand::{rngs::StdRng, SeedableRng};
use serde_json::json;
use sigmazero::data::{ReplayBuffer, ReplayBufferTensorData};
use sigmazero::evaluate::{evaluate_agents, EvaluationConfig};
use sigmazero::learning::train_on_replay;
use sigmazero::policy::{Agent, NNAgent};
use sigmazero::self_play::{self_play, SelfPlayConfig};
use tch::nn::{self, OptimizerConfig};
use tch::Device;

use game::XOGame;
use policies::{RandomAgent, XONNAgent};
use wandb::WandbRun;

const CHECKPOINT: &str = "best.ot";

const DEFAULT_ITERATIONS: usize = 20;
/// Games per iteration to train on, and extra ones to measure the test loss with.
/// These share out evenly between 12 threads, as 64 and 16 games each.
const TRAIN_GAMES: usize = 768;
const TEST_GAMES: usize = 192;
/// Train on the games from this many of the latest iterations
const WINDOW: usize = 5;
const BATCH_SIZE: usize = 256;
const EPOCHS: usize = 1;
const LEARNING_RATE: f64 = 1e-3;
/// Used once progress stalls, and when resuming
const FINE_TUNING_RATE: f64 = 1e-4;
/// Iterations in a row without a new best network that count as a stall
const STALL_ITERATIONS: usize = 3;
/// Score the new network needs against the best one to replace it
const PROMOTION_SCORE: f32 = 0.55;

const SELF_PLAY: SelfPlayConfig = SelfPlayConfig {
    games_per_thread: 64,
    search_steps: 200,
    temperature_moves: 12,
    dirichlet_alpha: 1.0,
    dirichlet_epsilon: 0.25,
};
const EVALUATION: EvaluationConfig = EvaluationConfig {
    n_openings: 100,
    opening_moves: 4,
    search_steps: 100,
    openings_per_thread: 8,
};

/// Networks are trained on a GPU if there is one. Games are always played on the CPU,
/// where evaluating this small network is quicker.
fn training_device() -> Device {
    if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else if tch::utils::has_mps() {
        Device::Mps
    } else {
        Device::Cpu
    }
}

fn n_threads() -> usize {
    // Leave a couple of cores free for everything else
    std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(2).max(1))
}

fn random_agent() -> RandomAgent<StdRng> {
    RandomAgent { rng: StdRng::from_entropy() }
}

/// Makes a copy of the network in `vs` to play with, which can go to another thread.
fn copy_agent(vs: &nn::VarStore) -> XONNAgent {
    let mut copy = nn::VarStore::new(Device::Cpu);
    let agent = XONNAgent::new(&copy);
    copy.copy(vs).expect("Copying the network failed");
    agent
}

fn optimiser(vs: &nn::VarStore, learning_rate: f64) -> nn::Optimizer {
    nn::Adam::default().build(vs, learning_rate).expect("Optimiser initialisation failed!")
}

fn to_training_data(games: ReplayBuffer<XOGame, 81>, device: Device) -> ReplayBufferTensorData {
    let mut data: ReplayBufferTensorData = games.augmented().into();
    data.to_device(device);
    data
}

/// Self-play data for one iteration. Train and test sets come from separate games, so
/// positions from one game (and their augmented copies) never end up on both sides.
fn generate_data<A: Agent<XOGame, 81> + Send>(
    agents: &mut [A],
    device: Device,
) -> (ReplayBufferTensorData, ReplayBufferTensorData) {
    (
        to_training_data(self_play(agents, TRAIN_GAMES, "training", &SELF_PLAY), device),
        to_training_data(self_play(agents, TEST_GAMES, "test", &SELF_PLAY), device),
    )
}

/// The settings to record with a wandb run
fn run_config(iterations: usize, resuming: bool, device: Device) -> serde_json::Value {
    json!({
        "iterations": iterations,
        "resumed": resuming,
        "device": format!("{device:?}"),
        "threads": n_threads(),
        "train_games": TRAIN_GAMES,
        "test_games": TEST_GAMES,
        "window": WINDOW,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "fine_tuning_rate": FINE_TUNING_RATE,
        "stall_iterations": STALL_ITERATIONS,
        "promotion_score": PROMOTION_SCORE,
        "self_play": {
            "games_per_thread": SELF_PLAY.games_per_thread,
            "search_steps": SELF_PLAY.search_steps,
            "temperature_moves": SELF_PLAY.temperature_moves,
            "dirichlet_alpha": SELF_PLAY.dirichlet_alpha,
            "dirichlet_epsilon": SELF_PLAY.dirichlet_epsilon,
        },
        "evaluation": {
            "n_openings": EVALUATION.n_openings,
            "opening_moves": EVALUATION.opening_moves,
            "search_steps": EVALUATION.search_steps,
        },
    })
}

/// The RL loop. Each iteration:
/// 1. the best network so far plays itself, with exploration;
/// 2. the current network carries on training, on games from recent iterations;
/// 3. if the current network beats the best one, it becomes the best and is saved.
///
/// When that hasn't happened for a few iterations, training goes back to the best network
/// and carries on from there with a lower learning rate.
///
/// Usage: `cargo run --release -- [iterations]`. Resumes from `best.ot` if it exists.
/// Results are reported to wandb; set `WANDB_MODE=disabled` to turn that off.
///
/// To play against `best.ot` instead: `cargo run --release -- play [x|o] [search steps]`.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "play") {
        if let Err(error) = play::run(&args[1..], CHECKPOINT) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return;
    }
    let iterations = args.first().map_or(DEFAULT_ITERATIONS, |arg| {
        arg.parse().expect("The number of iterations must be a whole number")
    });
    // Games run in parallel instead, so keep each network evaluation on one thread
    tch::set_num_threads(1);

    let device = training_device();
    println!("Training on {device:?}");
    let mut current_vs = nn::VarStore::new(device);
    let current = XONNAgent::new(&current_vs);
    let mut best_vs = nn::VarStore::new(Device::Cpu);
    let _best = XONNAgent::new(&best_vs); // creates the variables in best_vs

    let resuming = Path::new(CHECKPOINT).exists();
    if resuming {
        println!("Resuming from {CHECKPOINT}");
        current_vs.load(CHECKPOINT).expect(
            "Couldn't load the checkpoint. If it is from an older version of the network, move it away",
        );
    }
    best_vs.copy(&current_vs).unwrap();

    let mut learning_rate = if resuming { FINE_TUNING_RATE } else { LEARNING_RATE };
    let mut opt = optimiser(&current_vs, learning_rate);
    let mut iterations_since_best = 0;
    let mut window = VecDeque::new();
    let mut wandb = WandbRun::start(run_config(iterations, resuming, device));

    for iteration in 1..=iterations {
        println!("\n=== Iteration {iteration}/{iterations} ===");

        let start = Instant::now();
        // A new network knows nothing, so the first games come from the random agent
        let (train_data, test_data) = if iteration == 1 && !resuming {
            let mut agents: Vec<_> = (0..n_threads()).map(|_| random_agent()).collect();
            generate_data(&mut agents, device)
        } else {
            let mut agents: Vec<_> = (0..n_threads()).map(|_| copy_agent(&best_vs)).collect();
            generate_data(&mut agents, device)
        };
        let self_play_seconds = start.elapsed().as_secs_f32();
        window.push_back(train_data);
        if window.len() > WINDOW {
            window.pop_front();
        }

        let start = Instant::now();
        let losses = train_on_replay::<XONNAgent, XOGame, 81>(
            &current,
            &mut opt,
            &ReplayBufferTensorData::concat(&window),
            &test_data,
            BATCH_SIZE,
            EPOCHS,
        );
        let training_seconds = start.elapsed().as_secs_f32();

        let mut pairs: Vec<_> = (0..n_threads())
            .map(|_| (copy_agent(&current_vs), copy_agent(&best_vs)))
            .collect();
        let results = evaluate_agents(&mut pairs, &EVALUATION);
        let score = results.agent1_score();
        println!("Current vs best: score {score:.3} {results:?}");

        let promoted = score >= PROMOTION_SCORE;
        let mut report = json!({
            "iteration": iteration,
            "train/policy_loss": losses.train_policy,
            "train/value_loss": losses.train_value,
            "test/policy_loss": losses.test_policy,
            "test/value_loss": losses.test_value,
            "evaluation/score_vs_best": score,
            "evaluation/promoted": promoted as u8,
            "learning_rate": learning_rate,
            "time/self_play_seconds": self_play_seconds,
            "time/training_seconds": training_seconds,
        });

        if promoted {
            iterations_since_best = 0;
            best_vs.copy(&current_vs).unwrap();
            best_vs.save(CHECKPOINT).expect("Save Failed");
            println!("New best network, saved to {CHECKPOINT}");

            // A fixed opponent, to see progress across iterations
            let mut pairs: Vec<_> = (0..n_threads())
                .map(|_| (copy_agent(&best_vs), random_agent()))
                .collect();
            let results = evaluate_agents(&mut pairs, &EVALUATION);
            let score = results.agent1_score();
            println!("Best vs random agent: score {score:.3} {results:?}");
            report["evaluation/score_vs_random"] = json!(score);
        } else {
            iterations_since_best += 1;
            if iterations_since_best == STALL_ITERATIONS && learning_rate > FINE_TUNING_RATE {
                learning_rate = FINE_TUNING_RATE;
                println!("No progress, so going back to the best network with learning rate {learning_rate}");
                current_vs.copy(&best_vs).unwrap();
                opt = optimiser(&current_vs, learning_rate);
            }
        }

        if let Some(run) = &mut wandb {
            run.log(report);
        }
    }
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
use sigmazero::{
    game::{Game, GameStatus},
    mcts::{search, MCTS},
    policy::RawPolicy,
};

#[test]
fn test_model_save() {
    let device = Device::Cpu;
    let game = XOGame::default();
    let vs1 = nn::VarStore::new(device);
    let mut agent1 = XONNAgent::new(&vs1);
    let eval1 = agent1.eval_game(&game);
    let path = std::env::temp_dir().join(format!("model_test_{}.ot", std::process::id()));
    vs1.save(&path).expect("Save Failed");

    let mut vs2 = nn::VarStore::new(device);
    let mut agent2 = XONNAgent::new(&vs2);
    let loaded = vs2.load(&path);
    std::fs::remove_file(&path).expect("Couldn't remove the saved model");
    loaded.expect("Model load failed");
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
    let game = XOGame::default();
    let (policy, value) = agent.eval_game(&game);
    let mut mcts = MCTS::<XOGame, 81>::from_root_game_state(game);
    let leaf = *mcts.select().last().unwrap();
    assert_eq!(mcts.expand(leaf, &policy, value), -0.5);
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

#[cfg(test)]
fn play_two_games(temperature_moves: usize, dirichlet_epsilon: f32) -> Vec<String> {
    let config = SelfPlayConfig {
        games_per_thread: 1,
        search_steps: 30,
        temperature_moves,
        dirichlet_alpha: 1.0,
        dirichlet_epsilon,
    };
    (0..2)
        .map(|_| {
            let replay = self_play::<XOGame, _, 81>(&mut [FixedValueAgent(0.0)], 1, "test", &config);
            replay.games.iter().map(|g| g.to_string()).collect()
        })
        .collect()
}

#[test]
fn test_exploration_varies_games() {
    let games = play_two_games(0, 0.0);
    assert_eq!(games[0], games[1], "should be deterministic without exploration");
    let games = play_two_games(12, 0.0);
    assert_ne!(games[0], games[1], "sampling moves should vary the games");
    let games = play_two_games(0, 0.25);
    assert_ne!(games[0], games[1], "root noise should vary the games");
}

#[test]
fn test_training_updates_the_agent_in_place() {
    let vs = nn::VarStore::new(training_device());
    let agent = XONNAgent::new(&vs);
    let mut before = copy_agent(&vs);
    let game = XOGame::default();

    let config = SelfPlayConfig { search_steps: 10, ..SELF_PLAY };
    let data = to_training_data(self_play(&mut [random_agent()], 1, "test", &config), training_device());
    let mut opt = nn::Adam::default().build(&vs, 1e-3).unwrap();
    train_on_replay::<XONNAgent, XOGame, 81>(&agent, &mut opt, &data, &data, 32, 1);

    assert_ne!(copy_agent(&vs).eval_game(&game), before.eval_game(&game));
    assert_eq!(vs.len(), 8, "training should not add variables");
}

#[test]
fn test_evaluation_plays_each_opening_from_both_sides() {
    let config = EvaluationConfig { n_openings: 3, opening_moves: 4, search_steps: 10, openings_per_thread: 2 };
    // Identical deterministic agents: swapping sides must give mirrored results
    let mut pairs = [(FixedValueAgent(0.0), FixedValueAgent(0.0))];
    let results = evaluate_agents::<XOGame, 81, _, _>(&mut pairs, &config);
    assert_eq!(results.agent1_wins + results.agent2_wins + results.draws, 6);
    assert_eq!(results.agent1_wins, results.agent2_wins);
}

#[cfg(test)]
fn random_positions(n: usize) -> Vec<XOGame> {
    use rand::seq::SliceRandom;
    let mut rng = rand::thread_rng();
    let mut positions = Vec::new();
    while positions.len() < n {
        let mut game = XOGame::default();
        for _ in 0..positions.len() % 45 {
            let position = *game.valid_moves().choose(&mut rng).unwrap();
            game.take_turn(&position).unwrap();
            if !matches!(game.status(), GameStatus::InProgress { .. }) {
                break;
            }
        }
        if matches!(game.status(), GameStatus::InProgress { .. }) {
            positions.push(game);
        }
    }
    positions
}

#[test]
fn test_batched_evaluation_matches_single() {
    let mut agent = XONNAgent::new(&nn::VarStore::new(Device::Cpu));
    let games = random_positions(50);
    let batched = agent.eval_games(&games);
    assert_eq!(batched.len(), games.len());
    for (game, (policy, value)) in games.iter().zip(batched) {
        let (single_policy, single_value) = agent.eval_game(game);
        assert!((value - single_value).abs() < 1e-5);
        for (a, b) in policy.iter().zip(single_policy.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}

/// Gives every position its own arbitrary but repeatable policy and value.
#[cfg(test)]
struct HashAgent;

#[cfg(test)]
impl Agent<XOGame, 81> for HashAgent {
    fn eval_game(&mut self, game: &XOGame) -> (RawPolicy<81>, f32) {
        use rand::Rng;
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        game.to_string().hash(&mut hasher);
        let mut rng = StdRng::seed_from_u64(hasher.finish());
        (RawPolicy::new([(); 81].map(|_| rng.gen())), rng.gen_range(-1.0..1.0))
    }

    fn eval_features(&mut self, _: &tch::Tensor) -> (RawPolicy<81>, f32) {
        unimplemented!()
    }
}

#[test]
fn test_searching_trees_together_matches_separately() {
    let new_tree = |game: &XOGame| MCTS::<XOGame, 81>::from_root_game_state(*game);
    let games = random_positions(45);
    let mut together: Vec<_> = games.iter().map(new_tree).collect();
    search(&mut together, &mut HashAgent, 100);
    for (game, tree) in games.iter().zip(&together) {
        let mut alone = [new_tree(game)];
        search(&mut alone, &mut HashAgent, 100);
        assert_eq!(tree.select_best_child().1, alone[0].select_best_child().1);
    }
}

#[test]
fn test_self_play_games_are_complete() {
    let config = SelfPlayConfig { games_per_thread: 3, search_steps: 10, ..SELF_PLAY };
    let replay = self_play::<XOGame, _, 81>(&mut [HashAgent, HashAgent], 10, "test", &config);
    let starts: Vec<_> = (0..replay.len())
        .filter(|&i| replay.games[i].valid_moves().len() == 81)
        .collect();
    assert_eq!(starts.len(), 10);
    for (i, &start) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(replay.len());
        // A win is worth 1 to the player making the last move, and a draw 0
        let last = replay.values[end - 1];
        assert!(last == 1.0 || last == 0.0);
        for j in start..end {
            let sign = if (end - 1 - j) % 2 == 0 { 1.0 } else { -1.0 };
            assert_eq!(replay.values[j], sign * last);
            assert!((replay.policies[j].iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }
    }
}

#[test]
fn test_training_device_matches_cpu() {
    // Trains the same network on the same data on both devices. Trivial without a GPU.
    let config = SelfPlayConfig { search_steps: 10, ..SELF_PLAY };
    let replay = self_play(&mut [random_agent()], 2, "test", &config);
    let start = nn::VarStore::new(Device::Cpu);
    let _agent = XONNAgent::new(&start);
    let game = XOGame::default();

    let mut results = [Device::Cpu, training_device()].map(|device| {
        let data = to_training_data(replay.clone(), device);
        let mut vs = nn::VarStore::new(device);
        let agent = XONNAgent::new(&vs);
        vs.copy(&start).unwrap();
        // One step on the whole set without dropout, so nothing is random
        let mut opt = nn::Adam::default().build(&vs, 1e-3).unwrap();
        let (log_policy, value) = agent.forward(&data.features, false);
        let targets = data.policy_value.split_with_sizes([81, 1], -1);
        let loss = log_policy.kl_div(&targets[0], tch::Reduction::Sum, false) / data.len() as f64
            + value.mse_loss(&targets[1], tch::Reduction::Mean);
        opt.backward_step(&loss);
        copy_agent(&vs)
    });
    let (policy1, value1) = results[0].eval_game(&game);
    let (policy2, value2) = results[1].eval_game(&game);
    assert!((value1 - value2).abs() < 1e-3, "{value1} {value2}");
    for (a, b) in policy1.iter().zip(policy2.iter()) {
        assert!((a - b).abs() < 1e-3);
    }
}

#[test]
fn test_features_match_the_rules() {
    for game in random_positions(200) {
        // A policy that is 1 on legal moves, rotated and mirrored along with the board
        let mut legal = [0.0; 81];
        for position in game.valid_moves().iter() {
            legal[usize::from(*position)] = 1.0;
        }
        let (games, legal) = game.augmented_with_raw_policy(&RawPolicy::new(legal));
        for (game, legal) in games.iter().zip(legal) {
            let mut features = Vec::new();
            game.write_features(&mut features);
            assert_eq!(features.len() as i64, XOGame::FEATURES_SIZE);
            assert_eq!(features[5 * 81..], legal[..]);

            // Work out the won boards from the pieces alone
            for board in 0..9 {
                let cells: Vec<usize> = (0..9)
                    .map(|c| 9 * (board / 3 * 3 + c / 3) + board % 3 * 3 + c % 3)
                    .collect();
                for player in 0..2 {
                    let has = |c: usize| features[player * 81 + cells[c]] == 1.0;
                    let won = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]]
                        .iter()
                        .any(|line| line.iter().all(|&c| has(c)));
                    for &cell in &cells {
                        assert_eq!(features[(3 + player) * 81 + cell], won as u8 as f32);
                    }
                }
            }
        }
    }
}
