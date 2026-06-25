#!/usr/bin/env python3
"""本地 REINFORCE 训练脚本。

算法: 蒙特卡洛策略梯度，每手牌用 ep_return 加权 log_prob。
替换算法时只需改 train() 内的 loss 计算，env/编码/action 映射保持不变。
"""

from __future__ import annotations

import argparse
import os
from collections import deque

import torch
import torch.optim as optim

from slumbot_rl.encoding import build_obs_from_local_state
from slumbot_rl.local_holdem import LocalHoldemEnv
from slumbot_rl.policy import PolicyNet, save_policy


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = PolicyNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    env = LocalHoldemEnv(villain_policy=args.villain)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    returns_window = deque(maxlen=100)

    for episode in range(1, args.episodes + 1):
        obs = env.reset()
        log_probs = []
        ep_return = 0.0

        while not env.hand_done:
            obs_vec = build_obs_from_local_state(obs, obs["legal_mask"])
            mask = obs["legal_mask"]
            legal = [i for i, ok in enumerate(mask) if ok]
            if not legal:
                break

            obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
            logits = model(obs_t)
            logits = logits.masked_fill(~mask_t, -1e9)
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))

            _, reward, done, _ = env.step(int(action.item()))
            ep_return += reward
            if done:
                break
            obs = env._obs()

        if not log_probs:
            continue

        # REINFORCE: maximize E[ G * log pi(a|s) ]  => minimize -G * log_prob
        loss = torch.stack([-lp * ep_return for lp in log_probs]).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        returns_window.append(ep_return)
        if episode % args.log_every == 0:
            avg = sum(returns_window) / max(len(returns_window), 1)
            print(f"episode={episode} return={ep_return:.3f} avg100={avg:.3f} loss={loss.item():.4f}")

    save_policy(model, args.out)
    print(f"saved checkpoint -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local REINFORCE training for Slumbot RL")
    parser.add_argument("--episodes", type=int, default=5000, help="训练局数")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--villain", choices=["calling_station", "random"], default="calling_station")
    parser.add_argument("--out", default="checkpoints/policy.pt", help="模型保存路径")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
