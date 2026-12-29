//! What the web page calls. It's a plain C interface, so it needs no generated JavaScript:
//! numbers go in and out directly, and `state` points at bytes laid out as below.

use std::cell::RefCell;

use rand::{rngs::SmallRng, SeedableRng};
use sigmazero::game::{Game, GameStatus};
use sigmazero::mcts::{search, MCTS};

// These are shared with the command-line version, which can't be a dependency because it
// needs libtorch.
#[allow(dead_code)]
#[path = "../../ultimate-xos/src/board.rs"]
mod board;
#[allow(dead_code)]
#[path = "../../ultimate-xos/src/game.rs"]
pub mod game;
pub mod network;
#[allow(dead_code)]
#[path = "../../ultimate-xos/src/small_board.rs"]
mod small_board;

use board::XOPosition;
use game::{XOGame, XOPlayer};
use network::Network;

/// 81 cells (0 empty, 1 X, 2 O), 81 legal moves (0 or 1), 9 small board winners (like the
/// cells), the status, and the last move (255 if there isn't one).
/// Status: 1 X to move, 2 O to move, 3 X won, 4 O won, 5 draw.
/// Cells go left to right, then top to bottom, across the whole board.
const STATE_SIZE: usize = 81 + 81 + 9 + 1 + 1;

struct Engine {
    network: Option<Network>,
    game: XOGame,
    state: [u8; STATE_SIZE],
}

thread_local! {
    static ENGINE: RefCell<Engine> = RefCell::new(Engine {
        network: None,
        game: XOGame::default(),
        state: [0; STATE_SIZE],
    });
}

fn player_code(player: Option<XOPlayer>) -> u8 {
    player.map_or(0, |player| player as u8 + 1)
}

fn describe(game: &XOGame) -> [u8; STATE_SIZE] {
    let board = game.board();
    let mut state = [0; STATE_SIZE];
    for i in 0..81 {
        state[i] = player_code(board.get_cell(&XOPosition::from(i)));
    }
    if let GameStatus::InProgress { .. } = game.status() {
        for &position in game.valid_moves().iter() {
            state[81 + usize::from(position)] = 1;
        }
    }
    for i in 0..9 {
        let corner = XOPosition::from(3 * (i % 3) + 27 * (i / 3));
        state[162 + i] = player_code(board.small_board_winner(&corner));
    }
    state[171] = match *game.status() {
        GameStatus::InProgress { player } => player_code(Some(player)),
        GameStatus::Won { player } => player_code(Some(player)) + 2,
        GameStatus::Draw => 5,
    };
    state[172] = board.last_move().map_or(255, |position| usize::from(position) as u8);
    state
}

/// Memory for the page to write the weights to
#[no_mangle]
pub extern "C" fn allocate(size: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; size].into_boxed_slice()).cast()
}

/// Loads the network, and frees the memory. Returns 1 if it worked.
///
/// # Safety
/// `pointer` must come from `allocate(size)`, and not be used again.
#[no_mangle]
pub unsafe extern "C" fn load_network(pointer: *mut u8, size: usize) -> u32 {
    let bytes = Box::from_raw(std::ptr::slice_from_raw_parts_mut(pointer, size));
    let network = Network::from_bytes(&bytes);
    let loaded = network.is_some();
    ENGINE.with_borrow_mut(|engine| engine.network = network);
    loaded as u32
}

#[no_mangle]
pub extern "C" fn new_game() {
    ENGINE.with_borrow_mut(|engine| engine.game = XOGame::default());
}

/// Plays a move for whoever's turn it is. Returns 1 if it was legal, else does nothing.
#[no_mangle]
pub extern "C" fn play(cell: usize) -> u32 {
    if cell >= 81 {
        return 0;
    }
    ENGINE.with_borrow_mut(|engine| engine.game.take_turn(&XOPosition::from(cell)).is_ok()) as u32
}

/// The network's choice of move, which isn't played. With `vary` it samples from its search
/// instead of taking the best move, so that games differ. There must be a move to make and a
/// network, and at least 2 steps, as the first only expands the root.
#[no_mangle]
pub extern "C" fn choose_move(steps: usize, vary: u32, seed: u32) -> usize {
    ENGINE.with_borrow_mut(|engine| {
        let network = engine.network.as_mut().expect("The network isn't loaded");
        let mut trees = [MCTS::from_root_game_state(engine.game)];
        search(&mut trees, network, steps.max(2));
        let chosen = if vary != 0 {
            trees[0].sample_child(&mut SmallRng::seed_from_u64(seed as u64))
        } else {
            trees[0].select_best_child().0
        };
        let position = chosen.game_state.board().last_move();
        position.expect("A move was just played").into()
    })
}

/// Points to `STATE_SIZE` bytes describing the game, valid until the next call.
#[no_mangle]
pub extern "C" fn state() -> *const u8 {
    ENGINE.with_borrow_mut(|engine| {
        engine.state = describe(&engine.game);
        engine.state.as_ptr()
    })
}

#[test]
fn test_state_follows_the_game() {
    let read = || unsafe { std::slice::from_raw_parts(state(), STATE_SIZE) }.to_vec();
    new_game();
    let start = read();
    assert_eq!(start[81..162].iter().sum::<u8>(), 81);
    assert_eq!((start[171], start[172]), (1, 255));

    // The middle cell sends O to the middle board
    assert_eq!(play(40), 1);
    assert_eq!(play(0), 0);
    let state = read();
    assert_eq!((state[40], state[171], state[172]), (1, 2, 40));
    let legal: Vec<usize> = (0..81).filter(|i| state[81 + i] == 1).collect();
    assert_eq!(legal, [30, 31, 32, 39, 41, 48, 49, 50]);
}
