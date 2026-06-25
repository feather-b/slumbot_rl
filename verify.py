#!/usr/bin/env python3
"""分步可行性验证：规则解析 -> 本地环境 -> Slumbot API。

用法:
  PYTHONPATH=. python verify.py --skip-api     # 仅本地
  PYTHONPATH=. python verify.py                # 含 API 连通性测试
"""

from __future__ import annotations

import argparse
import sys

from slumbot_rl.action_mapping import action_id_to_incr, legal_action_mask
from slumbot_rl.local_holdem import LocalHoldemEnv
from slumbot_rl.parse_action import parse_action
from slumbot_rl.slumbot_client import SlumbotClient


def step1_parse_action() -> bool:
    """Step 1: 验证 action 解析与盲注初始状态。"""
    print("[Step 1] parse_action sanity")
    parsed = parse_action("")
    assert parsed["street_last_bet_to"] == 100
    assert parsed["pos"] == 1
    mask = legal_action_mask("")
    assert any(mask)
    incr = action_id_to_incr(1, parsed)
    assert incr in ("k", "c")
    print("  OK: empty action -> blinds, legal mask non-empty")
    return True


def step2_local_env(hands: int = 200) -> bool:
    """Step 2: 本地环境能否稳定打完一手牌。"""
    print(f"[Step 2] local env random play ({hands} hands)")
    env = LocalHoldemEnv(villain_policy="calling_station")
    done_count = 0
    for _ in range(hands):
        obs = env.reset()
        steps = 0
        while not env.hand_done and steps < 40:
            legal = [i for i, ok in enumerate(obs["legal_mask"]) if ok]
            if not legal:
                break
            action = legal[0]
            obs, _, done, _ = env.step(action)
            steps += 1
            if done:
                done_count += 1
                break
    rate = done_count / hands
    print(f"  finished_hands={done_count}/{hands} ({rate:.1%})")
    if rate < 0.9:
        print("  WARN: many hands did not finish cleanly")
        return False
    print("  OK")
    return True


def step3_slumbot_api(host: str) -> bool:
    """Step 3: 能否连上 slumbot.com 并成功 new_hand。"""
    print(f"[Step 3] Slumbot API connectivity ({host})")
    client = SlumbotClient(host=host)
    try:
        state = client.new_hand()
    except RuntimeError as exc:
        print(f"  FAIL: {exc}")
        print("  Tip: check network, or run later with --skip-api")
        return False
    print(f"  OK: new_hand client_pos={state.get('client_pos')} action={state.get('action')!r}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="slumbot.com")
    parser.add_argument("--skip-api", action="store_true", help="跳过 Step 3（无网络时）")
    parser.add_argument("--hands", type=int, default=200, help="Step 2 测试手数")
    args = parser.parse_args()

    ok = step1_parse_action() and step2_local_env(args.hands)
    if not args.skip_api:
        ok = ok and step3_slumbot_api(args.host)

    if ok:
        print("\nAll requested checks passed. Next:")
        print("  python train.py --episodes 5000 --out checkpoints/policy.pt")
        print("  python eval_local.py --checkpoint checkpoints/policy.pt --hands 2000")
        print("  python eval_slumbot.py --checkpoint checkpoints/policy.pt --hands 500")
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
