//! Play against the trained network in the terminal.

use std::fmt::Write as _;
use std::io::{self, BufRead, Write as _};
use std::path::Path;

use colored::Colorize;
use sigmazero::game::{Game, GameStatus};
use sigmazero::mcts::{search, MCTS};
use sigmazero::policy::NNAgent;
use tch::nn;
use tch::Device;

use crate::board::XOPosition;
use crate::game::{XOGame, XOPlayer};
use crate::policies::XONNAgent;

const USAGE: &str = "Usage: cargo run --release -- play [x|o] [search steps]";

const DEFAULT_SEARCH_STEPS: usize = 400;
/// For this many of its moves, the network samples from its search rather than playing
/// the best move, so that games differ.
const VARIED_MOVES: usize = 2;

#[derive(Debug, PartialEq)]
struct Options {
    human: XOPlayer,
    search_steps: usize,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        human: XOPlayer::X,
        search_steps: DEFAULT_SEARCH_STEPS,
    };
    for arg in args {
        match arg.to_lowercase().as_str() {
            "x" => options.human = XOPlayer::X,
            "o" => options.human = XOPlayer::O,
            number => match number.parse() {
                // The first step only expands the root, so choosing a move takes two
                Ok(steps) if steps >= 2 => options.search_steps = steps,
                Ok(_) => return Err("There must be at least 2 search steps".to_string()),
                Err(_) => return Err(format!("Don't understand '{arg}'")),
            },
        }
    }
    Ok(options)
}

/// Reads a cell such as "e5": column a-i, then row 1-9 from the top.
fn parse_move(input: &str) -> Option<XOPosition> {
    let &[column, row] = input.trim().to_ascii_lowercase().as_bytes() else {
        return None;
    };
    if !(b'a'..=b'i').contains(&column) || !(b'1'..=b'9').contains(&row) {
        return None;
    }
    Some(XOPosition::from(
        (column - b'a') as usize + 9 * (row - b'1') as usize,
    ))
}

fn move_name(position: XOPosition) -> String {
    let index: usize = position.into();
    format!("{}{}", (b'a' + (index % 9) as u8) as char, index / 9 + 1)
}

fn coloured(text: &str, player: XOPlayer) -> String {
    match player {
        XOPlayer::X => text.red().to_string(),
        XOPlayer::O => text.green().to_string(),
    }
}

/// The board with coordinates. Dots are legal moves, and the empty cells of a small board
/// that has been won are filled with the winner's letter in lower case.
fn render(game: &XOGame) -> String {
    let board = game.board();
    let over = !matches!(game.status(), GameStatus::InProgress { .. });
    let mut out = String::from("\n     a   b   c   d   e   f   g   h   i\n");
    for y in 0..9 {
        write!(out, " {}  ", y + 1).unwrap();
        for x in 0..9 {
            let position = XOPosition::from(x + 9 * y);
            let cell = if let Some(player) = board.get_cell(&position) {
                coloured(&player.to_string(), player)
            } else if let Some(winner) = board.small_board_winner(&position) {
                coloured(&winner.to_string().to_lowercase(), winner)
            } else if !over && board.is_valid_move(&position) {
                "·".to_string()
            } else {
                " ".to_string()
            };
            let mark = if board.last_move() == Some(position) { "-" } else { " " };
            let separator = match x {
                8 => "",
                2 | 5 => "‖",
                _ => "|",
            };
            write!(out, "{mark}{cell}{mark}{separator}").unwrap();
        }
        out.push('\n');
        if y < 8 {
            let line = if y % 3 == 2 { "=" } else { "-" };
            writeln!(out, "    {}", line.repeat(35)).unwrap();
        }
    }
    out
}

/// Asks until it gets a legal move. None if the player quits.
fn ask_for_move(game: &XOGame, input: &mut impl BufRead) -> io::Result<Option<XOPosition>> {
    loop {
        print!("Your move: ");
        io::stdout().flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            println!();
            return Ok(None);
        }
        if matches!(line.trim().to_lowercase().as_str(), "q" | "quit" | "exit") {
            return Ok(None);
        }
        match parse_move(&line) {
            None => println!("Type a column and a row, such as e5, or q to quit."),
            Some(position) if !game.board().is_valid_move(&position) => {
                println!("You can't play there. The dots show your legal moves.")
            }
            Some(position) => return Ok(Some(position)),
        }
    }
}

/// The game after the network's move.
fn network_move(game: &XOGame, agent: &mut XONNAgent, steps: usize, vary: bool) -> XOGame {
    let mut trees = [MCTS::from_root_game_state(*game)];
    search(&mut trees, agent, steps);
    if vary {
        trees[0].sample_child(&mut rand::thread_rng()).game_state
    } else {
        trees[0].select_best_child().0.game_state
    }
}

fn play_game(agent: &mut XONNAgent, options: &Options, input: &mut impl BufRead) -> io::Result<()> {
    let mut game = XOGame::default();
    let mut network_moves = 0;
    loop {
        match *game.status() {
            GameStatus::InProgress { player } if player == options.human => {
                println!("{}", render(&game));
                let Some(position) = ask_for_move(&game, input)? else {
                    return Ok(());
                };
                game.take_turn(&position).expect("The move was checked");
            }
            GameStatus::InProgress { .. } => {
                let vary = network_moves < VARIED_MOVES;
                game = network_move(&game, agent, options.search_steps, vary);
                network_moves += 1;
                let position = game.board().last_move().expect("A move was just played");
                println!("\nThe network plays {}", move_name(position));
            }
            GameStatus::Won { player } => {
                println!("{}", render(&game));
                let message = if player == options.human { "You win!" } else { "The network wins." };
                println!("{message}");
                return Ok(());
            }
            GameStatus::Draw => {
                println!("{}", render(&game));
                println!("It's a draw.");
                return Ok(());
            }
        }
    }
}

/// Runs `play`, given the arguments after it.
pub fn run(args: &[String], checkpoint: &str) -> Result<(), String> {
    let options = parse_options(args).map_err(|error| format!("{error}\n{USAGE}"))?;
    if !Path::new(checkpoint).exists() {
        return Err(format!("There is no {checkpoint} here. Train a network first."));
    }
    let mut vs = nn::VarStore::new(Device::Cpu);
    let mut agent = XONNAgent::new(&vs);
    vs.load(checkpoint)
        .map_err(|error| format!("Couldn't load {checkpoint}: {error}"))?;

    println!(
        "You are {}, against {checkpoint} with {} search steps. X goes first.",
        coloured(&options.human.to_string(), options.human),
        options.search_steps
    );
    println!("Type a column and a row, such as e5, or q to quit.");
    println!("Dots are your legal moves, and -X- marks the last move.");
    println!("Won small boards are filled with the winner's letter in lower case.");
    play_game(&mut agent, &options, &mut io::stdin().lock()).map_err(|error| error.to_string())
}

#[test]
fn test_move_names_round_trip() {
    for index in 0..81 {
        let position = XOPosition::from(index);
        assert_eq!(parse_move(&move_name(position)), Some(position));
    }
    assert_eq!(parse_move(" B1\n"), Some(XOPosition::from(1)));
    for bad in ["", "e", "5e", "j1", "a0", "e55", "é"] {
        assert_eq!(parse_move(bad), None, "{bad}");
    }
}

#[test]
fn test_parse_options() {
    let parse = |args: &[&str]| parse_options(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>());
    assert_eq!(
        parse(&[]),
        Ok(Options { human: XOPlayer::X, search_steps: DEFAULT_SEARCH_STEPS })
    );
    assert_eq!(parse(&["o", "50"]), Ok(Options { human: XOPlayer::O, search_steps: 50 }));
    assert!(parse(&["1"]).is_err());
    assert!(parse(&["z"]).is_err());
}
