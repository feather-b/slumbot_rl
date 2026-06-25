"""离散动作 ID 与 Slumbot incr 字符串 (k/c/f/bXXX) 的双向映射。"""

from __future__ import annotations

from .config import (
    ACTION_ALL_IN,
    ACTION_CHECK_CALL,
    ACTION_FOLD,
    ACTION_HALF_POT,
    ACTION_MIN_RAISE,
    ACTION_POT,
    BIG_BLIND,
    NUM_ACTIONS,
    STACK_SIZE,
)
from .parse_action import parse_action


def legal_action_mask_from_parsed(parsed: dict) -> list[bool]:
    """根据当前局面计算 6 类离散动作的合法掩码。"""
    mask = [False] * NUM_ACTIONS
    if parsed.get("error") or parsed.get("pos", -1) == -1:
        return mask

    street_last = parsed["street_last_bet_to"]
    total_last = parsed["total_last_bet_to"]
    last_bet_size = parsed["last_bet_size"]
    remaining = STACK_SIZE - street_last

    if last_bet_size > 0:
        mask[ACTION_FOLD] = True
        mask[ACTION_CHECK_CALL] = True  # call
    else:
        mask[ACTION_CHECK_CALL] = True  # check

    if remaining <= 0:
        return mask

    min_raise = BIG_BLIND if last_bet_size == 0 else max(last_bet_size, BIG_BLIND)
    min_raise = min(min_raise, remaining)
    target_min = street_last + min_raise
    if target_min <= STACK_SIZE:
        mask[ACTION_MIN_RAISE] = True

    half_pot = street_last + max(BIG_BLIND, (street_last + total_last) // 2)
    half_pot = min(half_pot, STACK_SIZE)
    if half_pot > street_last and half_pot >= target_min:
        mask[ACTION_HALF_POT] = True

    pot_target = street_last + max(BIG_BLIND, total_last)
    pot_target = min(pot_target, STACK_SIZE)
    if pot_target > street_last and pot_target >= target_min:
        mask[ACTION_POT] = True

    mask[ACTION_ALL_IN] = remaining > 0
    return mask


def legal_action_mask(action_str: str) -> list[bool]:
    return legal_action_mask_from_parsed(parse_action(action_str))


def action_id_to_incr(action_id: int, parsed: dict) -> str:
    """将策略网络输出的离散动作转为 API 所需的 incr 增量字符串。"""
    if parsed.get("error"):
        raise ValueError(parsed["error"])

    street_last = parsed["street_last_bet_to"]
    total_last = parsed["total_last_bet_to"]
    last_bet_size = parsed["last_bet_size"]
    remaining = STACK_SIZE - street_last

    if action_id == ACTION_FOLD:
        if last_bet_size == 0:
            raise ValueError("fold illegal when no bet")
        return "f"

    if action_id == ACTION_CHECK_CALL:
        return "c" if last_bet_size > 0 else "k"

    if action_id == ACTION_ALL_IN:
        return f"b{STACK_SIZE}"

    min_raise = BIG_BLIND if last_bet_size == 0 else max(last_bet_size, BIG_BLIND)
    min_raise = min(min_raise, remaining)
    target_min = street_last + min_raise

    if action_id == ACTION_MIN_RAISE:
        return f"b{target_min}"
    if action_id == ACTION_HALF_POT:
        half_pot = street_last + max(BIG_BLIND, (street_last + total_last) // 2)
        return f"b{min(half_pot, STACK_SIZE)}"
    if action_id == ACTION_POT:
        pot_target = street_last + max(BIG_BLIND, total_last)
        return f"b{min(pot_target, STACK_SIZE)}"

    raise ValueError(f"unknown action id {action_id}")
