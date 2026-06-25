#!/usr/bin/env python3
"""对战 slumbot.com API，统计真实 winnings / win_rate / BB100。

指标说明:
  winnings          本手净盈利（筹码）
  baseline_winnings 相对 baseline 策略的盈利
  bb_per_100        total_winnings / hands / BIG_BLIND * 100
"""

from __future__ import annotations

import argparse
import os
import time

from slumbot_rl.encoding import build_obs_from_slumbot_state
from slumbot_rl.policy import load_policy
from slumbot_rl.slumbot_client import SlumbotClient
from slumbot_rl.slumbot_runner import play_hand


def evaluate(args: argparse.Namespace) -> None:
    client = SlumbotClient(host=args.host)
    if args.username and args.password:
        client.login(args.username, args.password)
        print("logged in")

    model = load_policy(args.checkpoint, device="cpu")

    def policy(state: dict, mask: list[bool]) -> int:
        obs = build_obs_from_slumbot_state(state, mask)
        return model.choose_action(obs, mask, epsilon=0.0)

    total_winnings = 0
    total_baseline = 0
    wins = 0
    token = None

    for hand in range(args.hands):
        try:
            token, winnings, baseline, _ = play_hand(
                client, policy, token=token, debug=args.debug and hand < 3
            )
        except RuntimeError as exc:
            print(f"hand={hand} failed: {exc}")
            if args.stop_on_error:
                break
            time.sleep(args.sleep)
            continue

        if winnings is None:
            print(f"hand={hand} incomplete")
            continue

        total_winnings += winnings
        total_baseline += baseline or 0
        if winnings > 0:
            wins += 1

        if (hand + 1) % args.log_every == 0:
            bb100 = total_winnings / (hand + 1) / 100 * 100
            print(
                f"hands={hand+1} session_winnings={total_winnings} "
                f"win_rate={wins/(hand+1):.2%} bb_per_100={bb100:.2f}"
            )
        time.sleep(args.sleep)

    bb_per_100 = total_winnings / max(args.hands, 1) / 100 * 100
    print("=" * 55)
    print(f"completed_hands={args.hands}")
    print(f"total_winnings={total_winnings} chips")
    print(f"total_baseline_winnings={total_baseline} chips")
    print(f"win_rate={wins/max(args.hands,1):.2%}")
    print(f"bb_per_100={bb_per_100:.2f}")
    print("=" * 55)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate policy vs Slumbot API")
    parser.add_argument("--checkpoint", default="checkpoints/policy.pt")
    parser.add_argument("--hands", type=int, default=500, help="对战手数，建议 >=1000")
    parser.add_argument("--host", default="slumbot.com")
    parser.add_argument("--username", default=os.environ.get("SLUMBOT_USERNAME", ""))
    parser.add_argument("--password", default=os.environ.get("SLUMBOT_PASSWORD", ""))
    parser.add_argument("--sleep", type=float, default=0.05, help="每手间隔，避免 API 限流")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--debug", action="store_true", help="前 3 手打印动作细节")
    parser.add_argument("--stop-on-error", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
