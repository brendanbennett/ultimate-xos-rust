use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::{
    game::{Game, GameStatus, Player},
    mcts::MCTS,
    policy::Agent,
};
use indicatif::{ProgressBar, ProgressStyle};
use rand::seq::SliceRandom;

#[derive(Debug, Default)]
pub struct EvaluationResults {
    pub agent1_wins: usize,
    pub agent2_wins: usize,
    pub draws: usize,
}

impl EvaluationResults {
    /// Agent 1's score, counting a draw as half a win.
    pub fn agent1_score(&self) -> f32 {
        let n_games = self.agent1_wins + self.agent2_wins + self.draws;
        (self.agent1_wins as f32 + 0.5 * self.draws as f32) / n_games as f32
    }
}

#[derive(Debug, Clone)]
pub struct EvaluationConfig {
    /// Each opening is played twice, with the agents swapping sides.
    pub n_openings: usize,
    /// Random moves at the start of each game. Agents play deterministically, so
    /// without these every game between two networks would be the same.
    pub opening_moves: usize,
    pub search_steps: usize,
}

fn random_opening<G: Game<N>, const N: usize>(n_moves: usize) -> G {
    let mut rng = rand::thread_rng();
    'retry: loop {
        let mut game = G::default();
        for _ in 0..n_moves {
            let position = *game.valid_moves().choose(&mut rng).unwrap();
            game.take_turn(&position).expect("Valid move was rejected");
            if !matches!(game.status(), GameStatus::InProgress { .. }) {
                continue 'retry;
            }
        }
        return game;
    }
}

fn best_move<G: Game<N>, A: Agent<G, N>, const N: usize>(
    game: G,
    agent: &mut A,
    search_steps: usize,
) -> G {
    let mut mcts = MCTS::<G, A, N>::from_root_game_state(game, agent);
    mcts.search(search_steps);
    mcts.select_best_child().0.game_state
}

/// Plays agent 1 against agent 2, using one thread per pair in `agent_pairs`.
pub fn evaluate_agents<G, const N: usize, A1, A2>(
    agent_pairs: &mut [(A1, A2)],
    config: &EvaluationConfig,
) -> EvaluationResults
where
    G: Game<N>,
    A1: Agent<G, N> + Send,
    A2: Agent<G, N> + Send,
{
    let progress = ProgressBar::new(2 * config.n_openings as u64).with_style(
        ProgressStyle::with_template("[{elapsed_precise}] {bar:40} {pos}/{len} games").unwrap(),
    );
    let next_opening = AtomicUsize::new(0);

    let mut results = EvaluationResults::default();
    thread::scope(|scope| {
        let workers: Vec<_> = agent_pairs
            .iter_mut()
            .map(|(agent1, agent2)| {
                let (progress, next_opening) = (&progress, &next_opening);
                scope.spawn(move || {
                    let mut results = EvaluationResults::default();
                    while next_opening.fetch_add(1, Ordering::Relaxed) < config.n_openings {
                        let opening: G = random_opening(config.opening_moves);
                        for agent1_side in G::Player::PLAYERS {
                            let mut game = opening;
                            loop {
                                match *game.status() {
                                    GameStatus::InProgress { player } => {
                                        game = if player == agent1_side {
                                            best_move(game, agent1, config.search_steps)
                                        } else {
                                            best_move(game, agent2, config.search_steps)
                                        };
                                    }
                                    GameStatus::Draw => {
                                        results.draws += 1;
                                        break;
                                    }
                                    GameStatus::Won { player } => {
                                        if player == agent1_side {
                                            results.agent1_wins += 1;
                                        } else {
                                            results.agent2_wins += 1;
                                        }
                                        break;
                                    }
                                }
                            }
                            progress.inc(1);
                        }
                    }
                    results
                })
            })
            .collect();
        for worker in workers {
            let r = worker.join().expect("Evaluation thread panicked");
            results.agent1_wins += r.agent1_wins;
            results.agent2_wins += r.agent2_wins;
            results.draws += r.draws;
        }
    });
    progress.abandon();
    results
}
