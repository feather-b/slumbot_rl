"""与 slumbot.com 对战单手牌的循环逻辑。"""

from __future__ import annotations

from typing import Callable, Optional

from .action_mapping import action_id_to_incr, legal_action_mask
from .parse_action import parse_action
from .slumbot_client import SlumbotClient

# policy(state, legal_mask) -> action_id
PolicyFn = Callable[[dict, list[bool]], int]


def play_hand(
    client: SlumbotClient,
    policy: PolicyFn,
    token: Optional[str] = None,
    debug: bool = False,
) -> tuple[Optional[str], Optional[int], Optional[int], dict]:
    """打一手牌直到 winnings 出现（终局）或出错。

    Returns:
        token, winnings, baseline_winnings, last_state
    """
    state = client.new_hand(token)
    token = client.token

    while True:
        winnings = state.get("winnings")
        if winnings is not None:
            return token, winnings, state.get("baseline_winnings"), state

        action_str = state.get("action", "")
        parsed = parse_action(action_str)
        if "error" in parsed:
            return token, 0, 0, state

        mask = legal_action_mask(action_str)
        if not any(mask):
            return token, 0, 0, state

        state["_parsed"] = parsed
        action_id = policy(state, mask)
        incr = action_id_to_incr(action_id, parsed)
        if debug:
            print(f"hero incr={incr} action={action_str}")
        state = client.act(incr)

    return token, None, None, state
