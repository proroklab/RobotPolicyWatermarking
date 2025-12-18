import csv
import os
import time
import warnings
from collections import defaultdict
from typing import Any, Dict

import cv2
import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, set_composite_lp_aggregate
from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from tqdm import tqdm

from environments.set_up_environment import set_up_environment

set_composite_lp_aggregate(False).set()


@hydra.main(version_base=None, config_path="config_train_policy", config_name="config")
def main(cfg: DictConfig):

    print("\n")
    start_t = time.time()

    # Save config
    save_dir = HydraConfig.get().run.dir
    with open(os.path.join(save_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

    # Set devices
    print(f"\nUsing device: {cfg.device} for models.")
    print(f"Using environment_device: {cfg.environment_device} for environments.")
    device = torch.device(cfg.device)
    environment_device = torch.device(cfg.environment_device)

    # Create Environment, Policy and Value Function
    env_factory = set_up_environment(
        category=cfg.env.category,
        exp_name=cfg.env.exp_name,
        name=cfg.env.name,
        episode_length=cfg.env.episode_length,
        env_frequency=cfg.env.env_frequency,
        policy_frequency=cfg.env.policy_frequency,
        device=device,
        **cfg.env.args,
    )
    env = env_factory.get_learning_environment(
        environment_device=environment_device,
        num_workers=cfg.env.num_workers,
    )
    policy_module, value_module = env_factory.get_learning_modules(
        env=env,
        networks_hidden_layers=cfg.env.model.hidden_layers,
        networks_hidden_size=cfg.env.model.hidden_size,
    )

    # Create Data Collector
    total_frames = cfg.env.learning.frames_per_batch * cfg.env.learning.num_iters
    print(
        f"\nRunning for {total_frames} frames, "
        + f"split in {cfg.env.learning.num_iters} iterations "
        + f"of {cfg.env.learning.frames_per_batch} frames each."
    )
    print(
        f"Within each iteration, performing {cfg.env.learning.num_epochs} "
        + f"optimisation steps with minibatch {cfg.env.learning.minibatch_size}."
    )
    collector = SyncDataCollector(  # simpler collector class
        env,
        policy_module,
        frames_per_batch=cfg.env.learning.frames_per_batch,  # frames per iteration
        total_frames=total_frames,  # when to stop
        split_trajs=False,  # whether output should be split per traj
        device=environment_device,
        storing_device=device,
    )

    # Create a Replay Buffer (just to make sampling easier)
    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(
            max_size=cfg.env.learning.frames_per_batch, device=device
        ),
        sampler=SamplerWithoutReplacement(),  # no replacement sampling
        batch_size=cfg.env.learning.minibatch_size,
    )

    # Create the PPO loss
    loss_module = ClipPPOLoss(
        actor_network=policy_module,
        critic_network=value_module,
        clip_epsilon=cfg.env.learning.clip_epsilon,
        entropy_coef=cfg.env.learning.entropy_weight,
        critic_coef=cfg.env.learning.value_weight,
        normalize_advantage=cfg.env.learning.norm_advantage,
    )
    loss_module = env_factory.set_loss_module_keys(loss_module=loss_module)
    loss_module = loss_module.to(device)
    loss_module.make_value_estimator(
        ValueEstimators.GAE,
        gamma=cfg.env.learning.gamma,
        lmbda=cfg.env.learning.lmbda,
    )
    advantage_module = loss_module.value_estimator

    # Set Optimiser
    optim = torch.optim.Adam(loss_module.parameters(), cfg.env.learning.lr)

    # Create Logging
    print(f"\nInitialisation done in {time.time() - start_t} seconds. Starting run.\n")
    start_t = time.time()
    pbar = tqdm(total=total_frames)
    logs = initialise_metrics_logging(
        save_dir=save_dir,
        env_factory=env_factory,
        env=env,
        policy_module=policy_module,
        value_module=value_module,
    )

    # Iterate over training, using the collector
    for iteration, tensordict_data in enumerate(collector):

        # Reshape tensordict if needed to haev necessary keys
        tensordict_data = env_factory.set_tensordict(tensordict=tensordict_data)

        # Compute the advantage
        with torch.no_grad():
            advantage_module(
                tensordict_data,
                params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params,
            )

        # Add the data to the replay buffer
        data_view = tensordict_data.reshape(-1)
        replay_buffer.extend(data_view)

        # Learn
        for _ in range(cfg.env.learning.num_epochs):
            for _ in range(
                cfg.env.learning.frames_per_batch // cfg.env.learning.minibatch_size
            ):

                # Sample data from replay buffer
                subdata = replay_buffer.sample(cfg.env.learning.minibatch_size)

                # Compute loss
                loss_vals = loss_module(subdata)
                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )

                # Learn
                loss_value.backward()
                torch.nn.utils.clip_grad_norm_(
                    loss_module.parameters(), cfg.env.learning.max_grad_norm
                )
                optim.step()
                optim.zero_grad()

        # Update the policy weights in the Collector
        collector.update_policy_weights_()

        # Update metrics and logging
        logs = metrics_logging(
            save_dir=save_dir,
            iteration=iteration,
            step=iteration * cfg.env.learning.frames_per_batch,
            optimisation_epoch=iteration * cfg.env.learning.num_epochs,
            eval_frequency=cfg.env.learning.eval_frequency,
            eval_num_rollouts=cfg.env.learning.eval_num_rollouts,
            writing_frequency=cfg.env.learning.writing_frequency,
            logs=logs,
            tensordict_data=tensordict_data,
            env_factory=env_factory,
            env=env,
            policy_module=policy_module,
            value_module=value_module,
            device=device,
            environment_device=environment_device,
        )

        eval_str = (
            f"Eval return: {logs['eval reward (sum)'][-1]: 4.4f} "
            f"(init: {logs['eval reward (sum)'][0]: 4.4f}), "
            f"Eval step-count: {logs['eval step_count'][-1]}"
        )
        cum_reward_str = f"average reward: {logs['reward'][-1]: 4.4f} (init={logs['reward'][0]: 4.4f})"
        stepcount_str = f"step-count: {logs['step_count'][-1]}"
        pbar.update(tensordict_data.numel())
        pbar.set_description(", ".join([eval_str, cum_reward_str, stepcount_str]))

    print(
        f"\nRun done in {time.time() - start_t} seconds. Starting saving final metrics.\n"
    )
    start_t = time.time()

    # Saving final metrics and models
    logs = metrics_logging(
        save_dir=save_dir,
        iteration=iteration,
        step=iteration * cfg.env.learning.frames_per_batch,
        optimisation_epoch=iteration * cfg.env.learning.num_epochs,
        eval_frequency=cfg.env.learning.eval_frequency,
        eval_num_rollouts=cfg.env.learning.eval_num_rollouts,
        writing_frequency=cfg.env.learning.writing_frequency,
        logs=logs,
        tensordict_data=tensordict_data,
        env_factory=env_factory,
        env=env,
        policy_module=policy_module,
        value_module=value_module,
        device=device,
        environment_device=environment_device,
        final_metrics=True,
    )

    pbar.close()

    print(f"\nSaving metrics done in {time.time() - start_t} seconds.\n")


#####################
# Logging functions #


def initialise_metrics_logging(
    save_dir: str,
    env_factory: Any,
    env: Any,
    policy_module: TensorDictModule,
    value_module: TensorDictModule,
) -> Dict:
    """Initialise all logging objects, create the files."""

    with open(os.path.join(save_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iteration",
                "step",
                "optimisation_epoch",
                "train_reward",
                "train_step_count",
                "eval_reward",
                "eval_sum_reward",
                "eval_step_count",
            ]
        )

    env_factory.save_status(
        save_dir=save_dir,
        env=env,
        policy_module=policy_module,
        value_module=value_module,
    )

    logs: Dict = defaultdict(list)
    return logs


def metrics_logging(
    save_dir: str,
    iteration: int,
    step: int,
    optimisation_epoch: int,
    eval_frequency: int,
    eval_num_rollouts: int,
    writing_frequency: int,
    logs: Dict,
    tensordict_data: TensorDict,
    env_factory: Any,
    env: Any,
    policy_module: TensorDictModule,
    value_module: TensorDictModule,
    device: torch.device,
    environment_device: torch.device,
    final_metrics: bool = False,
) -> Dict:
    """Perform test rollouts, update logging objects, save status in files."""

    # Logging
    logs["reward"].append(
        tensordict_data.get(("next", *env_factory.reward_key)).mean().item()
    )
    logs["step_count"].append(
        tensordict_data.get(env_factory.step_count_key).max().item()
    )

    # Policy test evaluation
    if final_metrics or iteration % eval_frequency == 0:

        mean_reward = 0
        mean_return = 0
        mean_step_count = 0
        episode_rewards = []
        actions = []
        infos = []

        # If training, save the first gif only, else save all of them
        if final_metrics:
            gif_num_rollouts = eval_num_rollouts
            num_rollouts = 0
        else:
            gif_num_rollouts = 1
            num_rollouts = eval_num_rollouts - 1
        assert gif_num_rollouts + num_rollouts == eval_num_rollouts

        with torch.no_grad():

            # First, evaluations with gifs
            visu_env = env_factory.get_visualisation_environment(
                environment_device=environment_device,
                save_frames=True,
                norm_load=True,
                norm_env=env,
            )
            for rollout in range(gif_num_rollouts):

                # Rollout
                with set_exploration_type(ExplorationType.RANDOM):
                    tensordict = visu_env.rollout(
                        max_steps=env_factory.episode_length,
                        policy=policy_module,
                        auto_cast_to_device=True,
                        break_when_any_done=True,
                    )

                # Save datas
                episode_reward = env_factory.get_intrastep(
                    tensordict, "episode_reward", remove_batch=True
                )
                episode_rewards.append(episode_reward.squeeze(-1).cpu().numpy())
                action = env_factory.get_intrastep(
                    tensordict, "actions", remove_batch=True
                )
                actions.append(action.cpu().numpy())
                info = env_factory.get_tensor(tensordict, env_factory.info_key)
                infos.append(info[:, 0].cpu().numpy())
                reward = env_factory.get_tensor(tensordict, env_factory.reward_key)
                mean_reward += reward.mean().item()
                mean_return += episode_reward.max().item()
                step_count = env_factory.get_tensor(
                    tensordict, env_factory.step_count_key
                )
                mean_step_count += step_count.max().item()

                # Save MP4 video
                frames = (
                    env_factory.get_intrastep(
                        tensordict, "frames", remove_batch=True, include_reset=True
                    )
                    .cpu()
                    .numpy()
                )
                # NOTE: to make the code faster, downsample the frame before saving the video
                frames = frames[:: env_factory.action_repeat]
                fps = max(
                    1, int(1.0 / (env_factory.delta_t * env_factory.action_repeat))
                )
                if final_metrics:
                    file_name = os.path.join(
                        save_dir, f"trained_policy_run_end{rollout}.mp4"
                    )
                else:
                    file_name = os.path.join(
                        save_dir, f"training_policy_run_it{iteration}.mp4"
                    )

                # Get frame dimensions
                height, width = frames[0].shape[:2]

                # Create VideoWriter object
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = cv2.VideoWriter(file_name, fourcc, fps, (width, height))

                # Write frames
                for frame in frames:
                    # Convert RGB to BGR for OpenCV
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    out.write(frame_bgr)

                # Release the VideoWriter
                out.release()

            # Second, evaluations without gifs
            visu_env = env_factory.get_visualisation_environment(
                environment_device=environment_device,
                norm_load=True,
                norm_env=env,
            )
            for _ in range(num_rollouts):

                # Rollout
                with set_exploration_type(ExplorationType.RANDOM):
                    tensordict = visu_env.rollout(
                        max_steps=env_factory.episode_length,
                        policy=policy_module,
                        auto_cast_to_device=True,
                        break_when_any_done=True,
                    )

                # Save datas
                episode_reward = env_factory.get_intrastep(
                    tensordict, "episode_reward", remove_batch=True
                )
                episode_rewards.append(episode_reward.squeeze(-1).cpu().numpy())
                action = env_factory.get_intrastep(
                    tensordict, "actions", remove_batch=True
                )
                actions.append(action.cpu().numpy())
                info = env_factory.get_tensor(tensordict, env_factory.info_key)
                infos.append(info[:, 0].cpu().numpy())
                reward = env_factory.get_tensor(tensordict, env_factory.reward_key)
                mean_reward += reward.mean().item()
                mean_return += episode_reward.max().item()
                step_count = env_factory.get_tensor(
                    tensordict, env_factory.step_count_key
                )
                mean_step_count += step_count.max().item()

            # Update logging
            mean_reward = mean_reward / eval_num_rollouts
            mean_return = mean_return / eval_num_rollouts
            mean_step_count = mean_step_count / eval_num_rollouts
            logs["eval reward"].append(mean_reward)
            logs["eval reward (sum)"].append(mean_return)
            logs["eval step_count"].append(mean_step_count)

            # Save some debug plots
            num_subplots = actions[0].shape[1] + 1
            plt.figure(figsize=(10, num_subplots * 6))
            current_subplot = 1
            plt.subplot(num_subplots, 1, current_subplot)
            for rollout in range(eval_num_rollouts):
                plt.plot(episode_rewards[rollout], label=rollout)
            plt.title("Episode Reward")
            for action_dim in range(actions[0].shape[1]):
                current_subplot += 1
                plt.subplot(num_subplots, 1, current_subplot)
                for rollout in range(eval_num_rollouts):
                    plt.plot(actions[rollout][:, action_dim], label=rollout)
                plt.title(f"Action_{action_dim}")

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Tight layout not applied")
                plt.tight_layout()
            plt.legend()
            if final_metrics:
                file_name = os.path.join(
                    save_dir, f"trained_policy_run_end_actions.png"
                )
            else:
                file_name = os.path.join(
                    save_dir, f"training_policy_it{iteration}_actions.png"
                )
            plt.savefig(file_name)
            plt.close()

            # Save reward decomposition
            num_subplots = len(infos[0].keys()) + 2
            plt.figure(figsize=(10, num_subplots * 6))
            current_subplot = 1
            plt.subplot(num_subplots, 1, current_subplot)
            for rollout in range(eval_num_rollouts):
                plt.plot(episode_rewards[rollout], label=rollout)
            plt.title("Episode Reward")
            current_subplot = 2
            plt.subplot(num_subplots, 1, current_subplot)
            for rollout in range(eval_num_rollouts):
                reward = np.diff(episode_rewards[rollout], prepend=0)
                plt.plot(reward)
            plt.title("Timestep reward")
            for reward_key in infos[0].keys():
                current_subplot += 1
                plt.subplot(num_subplots, 1, current_subplot)
                for rollout in range(eval_num_rollouts):
                    plt.plot(infos[rollout][reward_key], label=rollout)
                plt.title(reward_key)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Tight layout not applied")
                plt.tight_layout()
            plt.legend()
            if final_metrics:
                file_name = os.path.join(
                    save_dir, f"trained_policy_run_end_rewards.png"
                )
            else:
                file_name = os.path.join(
                    save_dir, f"training_policy_it{iteration}_rewards.png"
                )
            plt.savefig(file_name)
            plt.close()

    # Write the status
    if final_metrics or iteration % writing_frequency == 0:

        # Write the metrics
        with open(os.path.join(save_dir, "metrics.csv"), "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    iteration,
                    step,
                    optimisation_epoch,
                    logs["reward"][-1],
                    logs["step_count"][-1],
                    logs["eval reward"][-1],
                    logs["eval reward (sum)"][-1],
                    logs["eval step_count"][-1],
                ]
            )

        # Write the env status, policy and value
        env_factory.save_status(
            save_dir=save_dir,
            env=env,
            policy_module=policy_module,
            value_module=value_module,
        )

        # Save some debug plots
        plt.figure(figsize=(10, 10))
        plt.subplot(2, 2, 1)
        plt.plot(logs["reward"])
        plt.title("training rewards (average)")
        plt.subplot(2, 2, 2)
        plt.plot(logs["step_count"])
        plt.title("Max step count (training)")
        plt.subplot(2, 2, 3)
        plt.plot(logs["eval reward (sum)"])
        plt.title("Return (test)")
        plt.subplot(2, 2, 4)
        plt.plot(logs["eval step_count"])
        plt.title("Max step count (test)")
        plt.savefig(os.path.join(save_dir, "debug_plot.png"))
        plt.close()

    return logs


if __name__ == "__main__":
    main()
