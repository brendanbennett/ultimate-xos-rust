use std::time::Instant;

use crate::{
    data::{ReplayBuffer, ReplayBufferTensorData},
    game::Game,
    policy::NNAgent,
};
use indicatif::{ProgressBar, ProgressStyle};
use tch::{nn::Optimizer, Kind, Tensor};

/// Average losses over an epoch.
#[derive(Debug, Clone, Copy, Default)]
pub struct Losses {
    pub train_policy: f64,
    pub train_value: f64,
    pub test_policy: f64,
    pub test_value: f64,
}

/// Policy and value losses for a batch, averaged over its positions.
fn batch_losses<A: NNAgent<G, N>, G: Game<N>, const N: usize>(
    nn_agent: &A,
    features: &Tensor,
    policy_values: &Tensor,
    train: bool,
) -> (Tensor, Tensor) {
    let targets = policy_values.split_with_sizes(&[N as i64, 1], -1);
    let (log_policy_est, value_est) = nn_agent.forward(features, train);
    // KL-divergence for prob distributions
    let policy_loss = log_policy_est.kl_div(&targets[0], tch::Reduction::Sum, false)
        / features.size()[0] as f64;
    let value_loss = value_est.mse_loss(&targets[1], tch::Reduction::Mean);
    (policy_loss, value_loss)
}

/// Trains `nn_agent` in place, so calling this again carries on from where it left off.
/// `opt` must have been built from the agent's VarStore. Returns the last epoch's losses.
pub fn train_on_replay<A: NNAgent<G, N>, G: Game<N>, const N: usize>(
    nn_agent: &A,
    opt: &mut Optimizer,
    train_data: &ReplayBufferTensorData,
    test_data: &ReplayBufferTensorData,
    batch_size: usize,
    epochs: usize,
) -> Losses {
    let device = train_data.device();
    if device != test_data.device() {
        panic!("Train device ({:?}) and test device ({:?}) mismatch.", device, test_data.device());
    }

    let progress_bar = ProgressBar::new(epochs as u64);
    progress_bar.set_style(
        ProgressStyle::with_template("{msg}\n[{elapsed_precise}] {bar:40} {pos}/{len} epochs")
            .unwrap(),
    );

    // The last partial batch is dropped in training but not in testing
    let train_batches = train_data.len() / batch_size;
    let test_batches = test_data.len().div_ceil(batch_size);
    assert!(train_batches > 0 && test_batches > 0, "Not enough data to train on");
    println!("Training for {} epochs on {} batches of {}...", epochs, train_batches, batch_size);
    let start = Instant::now();
    let mut losses = Losses::default();
    let mut summary = String::new();
    let zero = || Tensor::zeros([], (Kind::Float, device));
    for _ in 0..epochs {
        progress_bar.inc(1);
        // Summed on the device and only read once per epoch, as reading a value makes
        // a GPU finish all its queued work
        let mut train_loss = [zero(), zero()];
        let mut train_data_iterator = tch::data::Iter2::new(
            &train_data.features,
            &train_data.policy_value,
            batch_size as i64,
        );
        // Needed even though the data is already there: Iter2 moves it to the CPU otherwise
        train_data_iterator.to_device(device);
        train_data_iterator.shuffle();
        for (features, policy_values) in train_data_iterator {
            let (policy_loss, value_loss) = batch_losses(nn_agent, &features, &policy_values, true);
            train_loss[0] += policy_loss.detach();
            train_loss[1] += value_loss.detach();
            opt.backward_step(&(value_loss + policy_loss));
        }

        let mut test_loss = [zero(), zero()];
        let mut test_data_iterator = tch::data::Iter2::new(
            &test_data.features,
            &test_data.policy_value,
            batch_size as i64,
        );
        test_data_iterator.to_device(device);
        test_data_iterator.return_smaller_last_batch();
        for (features, policy_values) in test_data_iterator {
            let (policy_loss, value_loss) =
                tch::no_grad(|| batch_losses(nn_agent, &features, &policy_values, false));
            test_loss[0] += policy_loss;
            test_loss[1] += value_loss;
        }
        losses = Losses {
            train_policy: train_loss[0].double_value(&[]) / (train_batches as f64),
            train_value: train_loss[1].double_value(&[]) / (train_batches as f64),
            test_policy: test_loss[0].double_value(&[]) / (test_batches as f64),
            test_value: test_loss[1].double_value(&[]) / (test_batches as f64),
        };
        summary = format!(
            "Train - Policy loss: {:.4e}, Value loss: {:.4e} | Test - Policy loss: {:.4e}, Value loss: {:.4e}",
            losses.train_policy, losses.train_value, losses.test_policy, losses.test_value,
        );
        progress_bar.set_message(summary.clone());
    }
    progress_bar.finish();
    let duration = start.elapsed();
    println!("Completed training in {:.2} seconds\n{}", duration.as_secs_f32(), summary);
    losses
}
