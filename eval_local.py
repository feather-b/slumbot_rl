#!/usr/bin/env python3
"""本地环境评估：统计 win_rate 与 bb_per_100。

用于验证训练是否有效，通过后再跑 eval_slumbot.py 对战真实 Slumbot。
"""

from __future__ import annotations

import argparse

from slumbot_rl.encoding import build_obs_from_local_state
from slumbot_rl.local_holdem import LocalHoldemEnv
from slumbot_rl.policy import load_policy


def evaluate(args: argparse.Namespace) -> None:
    model = load_policy(args.checkpoint, device="cpu")
    env = LocalHoldemEnv(villain_policy=args.villain)

    total_bb = 0.0
    wins = 0
    for hand in range(args.hands):
        obs = env.reset()
        while not env.hand_done:
            obs_vec = build_obs_from_local_state(obs, obs["legal_mask"])
            action = model.choose_action(obs_vec, obs["legal_mask"], epsilon=0.0)
            _, reward, done, info = env.step(action)
            if done:
                total_bb += reward
                if reward > 0:
                    wins += 1
                if info.get("error"):
                    print(f"illegal action at hand {hand}")
                break
            obs = env._obs()

    win_rate = wins / args.hands
    bb_per_100 = total_bb / args.hands * 100
    print("=" * 50)
    print(f"hands={args.hands} villain={args.villain}")
    print(f"win_rate={win_rate:.2%}")
    print(f"bb_per_100={bb_per_100:.2f}")
    print("=" * 50)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/policy.pt")
    parser.add_argument("--hands", type=int, default=2000)
    parser.add_argument("--villain", choices=["calling_station", "random"], default="calling_station")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
