use core::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::data::ReplayBuffer;
use crate::game::{Game, GameStatus};
use crate::policy::{Agent, RawPolicy};
use ego_tree::{NodeId, NodeMut, NodeRef, Tree};
use indicatif::{ProgressBar, ProgressStyle};
use itertools::izip;
use rand::seq::SliceRandom;
use rand::Rng;
use rand_distr::{Dirichlet, Distribution};

pub struct GameNode<G: Game<N>, const N: usize> {
    num_visits: u32,
    prior_prob: f32,
    total_value: f32,
    action_value: f32,
    pub game_state: G,
    node_state: GameNodeState,
    previous_action: Option<G::Position>, // Only None for root
}

impl<G: Game<N>, const N: usize> GameNode<G, N> {
    pub fn new(
        prior_prob: f32,
        game_state: G,
        node_state: GameNodeState,
        previous_action: Option<G::Position>,
    ) -> Self {
        Self {
            num_visits: 0,
            prior_prob,
            total_value: 0.0,
            action_value: 0.0,
            game_state,
            node_state,
            previous_action,
        }
    }

    pub fn is_terminal(&self) -> bool {
        !matches!(
            self.game_state.status(),
            GameStatus::InProgress { player: _ }
        )
    }

    pub fn update_action_value(&mut self) {
        self.action_value = self.total_value / self.num_visits as f32;
    }
}

impl<G: Game<N>, const N: usize> fmt::Display for GameNode<G, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}, ",
            if let Some(prev_action) = &self.previous_action {
                prev_action.to_string()
            } else {
                "Root".to_string()
            }
        )?;
        write!(f, "{:?}, N={}", self.node_state, self.num_visits)?;
        Ok(())
    }
}

#[derive(Debug)]
pub enum GameNodeState {
    Expanded { is_terminal: bool },
    NotExpanded,
}

type MCTSTree<G, const N: usize> = Tree<GameNode<G, N>>;

pub struct MCTS<G: Game<N>, const N: usize> {
    tree: MCTSTree<G, N>,
    c_puct: f32,
}

impl<G: Game<N>, const N: usize> MCTS<G, N> {
    /// If the leaf ends the game, marks it as expanded and returns its value.
    fn expand_terminal(&mut self, leaf_node_id: NodeId) -> Option<f32> {
        let mut leaf_node = self.tree.get_mut(leaf_node_id).unwrap();
        if !leaf_node.value().is_terminal() {
            return None;
        }
        leaf_node.value().node_state = GameNodeState::Expanded { is_terminal: true };
        // Because can only win on your own move
        Some(leaf_node.value().game_state.status().into())
    }

    /// Adds the leaf's children, given the agent's evaluation of the leaf. Returns the
    /// value to back up.
    pub fn expand(&mut self, leaf_node_id: NodeId, policy: &RawPolicy<N>, value: f32) -> f32 {
        let mut leaf_node: NodeMut<'_, GameNode<G, N>> = self.tree.get_mut(leaf_node_id).unwrap();
        if leaf_node.has_children() {
            panic!("leaf node already has children! (Probably already expanded)")
        };
        leaf_node.value().node_state = GameNodeState::Expanded { is_terminal: false };

        let game_state = leaf_node.value().game_state;
        for (valid_move, prior_prob) in policy.mask_policy(&game_state) {
            let mut child_state = game_state;
            _ = child_state.take_turn(&valid_move);
            let child_node = GameNode::new(
                prior_prob,
                child_state,
                GameNodeState::NotExpanded,
                Some(valid_move),
            );

            leaf_node.append(child_node);
        }

        // The agent scores the position for the player to move, but a node's value
        // belongs to the player who moved into it (as for terminal nodes).
        -value
    }

    pub fn select(&self) -> Vec<NodeId> {
        // Initialise the search at root
        let mut base_node = self.tree.root();
        let mut node_chain = Vec::<NodeId>::new();
        loop {
            node_chain.push(base_node.id());

            if !matches!(
                base_node.value().node_state,
                GameNodeState::Expanded { is_terminal: false }
            ) {
                return node_chain;
            }

            let mut n_vals = Vec::<u32>::new();
            let mut q_vals = Vec::<f32>::new();
            let mut p_vals = Vec::<f32>::new();
            for child_node in base_node.children() {
                let game_node: &GameNode<G, N> = child_node.value();
                n_vals.push(game_node.num_visits);
                q_vals.push(game_node.action_value);
                p_vals.push(game_node.prior_prob);
            }
            let sum_sqrt: f32 = (n_vals.iter().sum::<u32>() as f32).sqrt();
            let ucts: Vec<f32> = izip!(n_vals, q_vals, p_vals)
                .map(|(n, q, p)| q + self.c_puct * p * sum_sqrt / ((1 + n) as f32))
                .collect();
            let selected_index = ucts
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(index, _)| index)
                .expect("Children list is empty!");
            base_node = base_node.children().nth(selected_index).unwrap();
        }
    }

    pub fn backup(&mut self, node_chain: Vec<NodeId>, value: f32) {
        let mut value = value;
        for node_id in node_chain.into_iter().rev() {
            let mut node = self.tree.get_mut(node_id).expect("No node found");
            let game_node: &mut GameNode<G, N> = node.value();
            game_node.num_visits += 1;
            game_node.total_value += value;
            game_node.update_action_value();

            value = value * -1.;
        }
    }

    pub fn select_best_child(&self) -> (&GameNode<G, N>, RawPolicy<N>) {
        let mut num_sum: f32 = 0.0;
        let mut policy: [f32; N] = [0.0; N];
        let mut max_num: u32 = 0;
        let mut best_child: Option<NodeRef<'_, GameNode<G, N>>> = None;
        for child in self.tree.root().children() {
            num_sum += child.value().num_visits as f32;
            if child.value().num_visits > max_num {
                // always takes first best value
                max_num = child.value().num_visits;
                best_child = Some(child);
            }
            policy[child.value().previous_action.unwrap().into()] = child.value().num_visits as f32;
        }
        policy = policy.map(|n| n / num_sum);

        (
            best_child.expect("No children found!").value(),
            RawPolicy::new(policy),
        )
    }

    /// Picks a child of the root with probability proportional to its visit count.
    pub fn sample_child<R: Rng>(&self, rng: &mut R) -> &GameNode<G, N> {
        let children: Vec<_> = self.tree.root().children().collect();
        children
            .choose_weighted(rng, |child| child.value().num_visits)
            .expect("No visited children found!")
            .value()
    }

    /// Mixes Dirichlet noise into the priors of the root's children, so that search
    /// also tries moves the agent considers unlikely. The root must be expanded.
    pub fn add_root_noise<R: Rng>(&mut self, alpha: f32, epsilon: f32, rng: &mut R) {
        let child_ids: Vec<NodeId> = self.tree.root().children().map(|c| c.id()).collect();
        if child_ids.len() < 2 {
            return;
        }
        let noise = Dirichlet::new_with_size(alpha, child_ids.len())
            .expect("Dirichlet alpha must be positive")
            .sample(rng);
        for (id, noise) in child_ids.into_iter().zip(noise) {
            let mut child = self.tree.get_mut(id).unwrap();
            let prior = &mut child.value().prior_prob;
            *prior = (1.0 - epsilon) * *prior + epsilon * noise;
        }
    }

    pub fn from_root_game_state(root_game_state: G) -> Self {
        Self {
            tree: MCTSTree::new(GameNode::new(
                0.0,
                root_game_state,
                GameNodeState::NotExpanded,
                None,
            )),
            c_puct: 1.,
        }
    }
}

/// Runs `search_steps` steps of search on every tree. The trees are independent, but
/// advance together so that the agent can evaluate one leaf from each in a batch.
pub fn search<G: Game<N>, A: Agent<G, N>, const N: usize>(
    trees: &mut [MCTS<G, N>],
    agent: &mut A,
    search_steps: usize,
) {
    for _ in 0..search_steps {
        let mut leaves = Vec::with_capacity(trees.len());
        let mut leaf_games = Vec::with_capacity(trees.len());
        for (i, tree) in trees.iter_mut().enumerate() {
            let node_chain = tree.select();
            let leaf_id = *node_chain.last().unwrap();
            if let Some(value) = tree.expand_terminal(leaf_id) {
                tree.backup(node_chain, value);
            } else {
                leaf_games.push(tree.tree.get(leaf_id).unwrap().value().game_state);
                leaves.push((i, node_chain));
            }
        }
        if leaves.is_empty() {
            continue;
        }

        let evaluations = tch::no_grad(|| agent.eval_games(&leaf_games));
        assert_eq!(evaluations.len(), leaves.len());
        for ((i, node_chain), (policy, value)) in leaves.into_iter().zip(evaluations) {
            let value = trees[i].expand(*node_chain.last().unwrap(), &policy, value);
            trees[i].backup(node_chain, value);
        }
    }
}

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
