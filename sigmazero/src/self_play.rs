use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::data::ReplayBuffer;
use crate::game::Game;
use crate::mcts::{search, MCTS};
use crate::policy::{Agent, RawPolicy};
use indicatif::{ProgressBar, ProgressStyle};
use rand::Rng;

#[derive(Debug, Clone)]
pub struct SelfPlayConfig {
    /// Most games each thread plays at once, evaluating their positions together
    pub games_per_thread: usize,
    pub search_steps: usize,
    /// For this many moves at the start of a game, sample the move in proportion to
    /// its visit count. After that, always play the most visited move.
    pub temperature_moves: usize,
    /// Shape of the root noise: around 10 / (typical number of legal moves).
    pub dirichlet_alpha: f32,
    /// Share of the root priors that is noise. 0 turns noise off.
    pub dirichlet_epsilon: f32,
}

struct GameInProgress<G: Game<N>, const N: usize> {
    /// Positions so far, and the search policy for each one a move was played from
    games: Vec<G>,
    policies: Vec<RawPolicy<N>>,
    final_value: Option<f32>,
}

impl<G: Game<N>, const N: usize> GameInProgress<G, N> {
    fn new() -> Self {
        Self {
            games: vec![G::default()],
            policies: Vec::new(),
            final_value: None,
        }
    }

    /// Plays a move, using the finished search of the latest position.
    fn play_move<R: Rng>(&mut self, mcts: &MCTS<G, N>, temperature_moves: usize, rng: &mut R) {
        let (best_child, raw_policy) = mcts.select_best_child();
        let next = if self.policies.len() < temperature_moves {
            mcts.sample_child(rng)
        } else {
            best_child
        };
        self.policies.push(raw_policy);
        if next.is_terminal() {
            self.final_value = Some(next.game_state.status().into());
        } else {
            self.games.push(next.game_state);
        }
    }

    fn append_to(mut self, buffer: &mut ReplayBuffer<G, N>) {
        let final_value = self.final_value.expect("Game isn't finished");
        // The last position is the winner's to move, and the sign alternates back from there
        let mut values: Vec<f32> = (0..self.games.len())
            .map(|i| if i % 2 == 0 { final_value } else { -final_value })
            .collect();
        values.reverse();
        buffer.append(&mut self.games, &mut values, &mut self.policies);
    }
}

/// Plays one move in every game.
fn play_moves<G: Game<N>, A: Agent<G, N>, R: Rng, const N: usize>(
    games: &mut [GameInProgress<G, N>],
    agent: &mut A,
    config: &SelfPlayConfig,
    rng: &mut R,
) {
    let mut trees: Vec<MCTS<G, N>> = games
        .iter()
        .map(|game| MCTS::from_root_game_state(*game.games.last().unwrap()))
        .collect();
    // The first step expands the roots
    search(&mut trees, agent, 1);
    if config.dirichlet_epsilon > 0.0 {
        for tree in &mut trees {
            tree.add_root_noise(config.dirichlet_alpha, config.dirichlet_epsilon, rng);
        }
    }
    search(&mut trees, agent, config.search_steps.saturating_sub(1));

    for (game, tree) in games.iter_mut().zip(&trees) {
        game.play_move(tree, config.temperature_moves, rng);
    }
}

/// Plays `n_games` games of self-play, using one thread per agent in `agents`.
/// `purpose` says what the games are for in the printed progress, such as "training".
pub fn self_play<G, A, const N: usize>(
    agents: &mut [A],
    n_games: usize,
    purpose: &str,
    config: &SelfPlayConfig,
) -> ReplayBuffer<G, N>
where
    G: Game<N> + Send,
    A: Agent<G, N> + Send,
{
    assert!(config.games_per_thread > 0);
    // Share the games out, so that a few threads don't take them all
    let games_per_thread = config.games_per_thread.min(n_games.div_ceil(agents.len()));
    println!("Playing {} {} games", n_games, purpose);
    let progress = ProgressBar::new(n_games as u64).with_style(
        ProgressStyle::with_template("[{elapsed_precise}] {bar:40} {pos}/{len} games").unwrap(),
    );
    let start = Instant::now();
    let next_game = AtomicUsize::new(0);

    let mut buffer = ReplayBuffer::default();
    thread::scope(|scope| {
        let workers: Vec<_> = agents
            .iter_mut()
            .map(|agent| {
                let (progress, next_game) = (&progress, &next_game);
                scope.spawn(move || {
                    let mut rng = rand::thread_rng();
                    let mut buffer = ReplayBuffer::<G, N>::default();
                    let mut games = Vec::<GameInProgress<G, N>>::new();
                    loop {
                        // Replace finished games to keep the batch full
                        while games.len() < games_per_thread
                            && next_game.fetch_add(1, Ordering::Relaxed) < n_games
                        {
                            games.push(GameInProgress::new());
                        }
                        if games.is_empty() {
                            break;
                        }
                        play_moves(&mut games, agent, config, &mut rng);

                        let (finished, unfinished): (Vec<_>, Vec<_>) =
                            games.into_iter().partition(|game| game.final_value.is_some());
                        games = unfinished;
                        for game in finished {
                            game.append_to(&mut buffer);
                            progress.inc(1);
                        }
                    }
                    buffer
                })
            })
            .collect();
        for worker in workers {
            let mut b = worker.join().expect("Self-play thread panicked");
            buffer.append(&mut b.games, &mut b.values, &mut b.policies);
        }
    });
    progress.abandon();
    println!(
        "Generated {} {} games with {} states in {:.2} seconds",
        n_games,
        purpose,
        buffer.len(),
        start.elapsed().as_secs_f32()
    );

    buffer
}
