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

pub struct MCTS<'a, G: Game<N>, A: Agent<G, N>, const N: usize> {
    tree: MCTSTree<G, N>,
    c_puct: f32,
    agent: &'a mut A,
}

impl<'a, G: Game<N>, A: Agent<G, N>, const N: usize> MCTS<'a, G, A, N> {
    pub fn expand(&mut self, leaf_node_id: NodeId) -> f32 {
        let mut leaf_node: NodeMut<'_, GameNode<G, N>> = self.tree.get_mut(leaf_node_id).unwrap();
        if leaf_node.value().is_terminal() {
            leaf_node.value().node_state = GameNodeState::Expanded { is_terminal: true };

            let status = leaf_node.value().game_state.status();
            // Because can only win on your own move
            return status.into();
        } else {
            if leaf_node.has_children() {
                panic!("leaf node already has children! (Probably already expanded)")
            };
            leaf_node.value().node_state = GameNodeState::Expanded { is_terminal: false };

            let (policy, value) = tch::no_grad(|| self.agent.eval_game(&leaf_node.value().game_state));

            for (valid_move, prior_prob) in policy.mask_policy(&leaf_node.value().game_state) {
                let mut child_state = leaf_node.value().game_state;
                _ = child_state.take_turn(&valid_move);
                // init node, evaluate children an take mean of values as action value
                let child_node = GameNode::new(
                    prior_prob,
                    child_state,
                    GameNodeState::NotExpanded,
                    Some(valid_move),
                );

                leaf_node.append(child_node);
            }

            // The agent scores the position for the player to move, but a node's value
            // belongs to the player who moved into it (as in the terminal case above).
            return -value;
        }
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

    pub fn search(&mut self, search_steps: usize) {
        for _ in 0..search_steps {
            let node_chain = self.select();
            let value = self.expand(*node_chain.last().unwrap());
            self.backup(node_chain, value);
        }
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

    pub fn from_root_game_state(root_game_state: G, agent: &'a mut A) -> Self {
        Self {
            tree: MCTSTree::new(GameNode::new(
                0.0,
                root_game_state,
                GameNodeState::NotExpanded,
                None,
            )),
            c_puct: 1.,
            agent,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SelfPlayConfig {
    pub search_steps: usize,
    /// For this many moves at the start of a game, sample the move in proportion to
    /// its visit count. After that, always play the most visited move.
    pub temperature_moves: usize,
    /// Shape of the root noise: around 10 / (typical number of legal moves).
    pub dirichlet_alpha: f32,
    /// Share of the root priors that is noise. 0 turns noise off.
    pub dirichlet_epsilon: f32,
}

fn play_game<G: Game<N>, A: Agent<G, N>, const N: usize>(
    agent: &mut A,
    config: &SelfPlayConfig,
) -> ReplayBuffer<G, N> {
    let mut rng = rand::thread_rng();
    let mut games = vec![G::default()];
    let mut policies = Vec::<RawPolicy<N>>::new();
    let final_value: f32 = loop {
        let mut mcts = MCTS::<G, A, N>::from_root_game_state(*games.last().unwrap(), agent);
        // The first step expands the root
        mcts.search(1);
        if config.dirichlet_epsilon > 0.0 {
            mcts.add_root_noise(config.dirichlet_alpha, config.dirichlet_epsilon, &mut rng);
        }
        mcts.search(config.search_steps.saturating_sub(1));

        let (best_child, raw_policy) = mcts.select_best_child();
        let next = if policies.len() < config.temperature_moves {
            mcts.sample_child(&mut rng)
        } else {
            best_child
        };
        policies.push(raw_policy);

        if next.is_terminal() {
            break next.game_state.status().into();
        }
        games.push(next.game_state);
    };
    // The last position is the winner's to move, and the sign alternates back from there
    let mut values: Vec<f32> = (0..games.len())
        .map(|i| if i % 2 == 0 { final_value } else { -final_value })
        .collect();
    values.reverse();
    ReplayBuffer::new(games, values, policies)
}

/// Plays `n_games` games of self-play, using one thread per agent in `agents`.
pub fn self_play<G, A, const N: usize>(
    agents: &mut [A],
    n_games: usize,
    config: &SelfPlayConfig,
) -> ReplayBuffer<G, N>
where
    G: Game<N> + Send,
    A: Agent<G, N> + Send,
{
    println!("Playing {} self-play games", n_games);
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
                    let mut buffer = ReplayBuffer::<G, N>::default();
                    while next_game.fetch_add(1, Ordering::Relaxed) < n_games {
                        let mut game = play_game(agent, config);
                        buffer.append(&mut game.games, &mut game.values, &mut game.policies);
                        progress.inc(1);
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
        "generated {} Games with {} states in {:.2} seconds",
        n_games,
        buffer.len(),
        start.elapsed().as_secs_f32()
    );

    buffer
}
