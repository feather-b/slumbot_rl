"""策略网络观测向量编码。

向量结构 (OBS_DIM = 119):
  [0:52)    手牌 one-hot
  [52:104)  公共牌 one-hot
  [104:108) 当前街 one-hot (4 街)
  [108:113) 归一化标量 (street_bet, total_bet, last_raise, pos, has_legal)
  [113:119) 合法动作掩码 (6 维)
"""

from __future__ import annotations

from typing import Iterable

from .config import NUM_ACTIONS, NUM_STREETS, STACK_SIZE, RANKS, SUITS


def card_index(card: str) -> int:
    """'Ah' -> 1..52 的牌索引。"""
    if len(card) != 2:
        return 0
    rank = RANKS.index(card[0]) if card[0] in RANKS else 0
    suit = SUITS.index(card[1]) if card[1] in SUITS else 0
    return rank * 4 + suit + 1


def encode_cards(cards: Iterable[str], max_cards: int = 7) -> list[float]:
    vec = [0.0] * 52
    for i, card in enumerate(cards):
        if i >= max_cards:
            break
        idx = card_index(card) - 1
        if 0 <= idx < 52:
            vec[idx] = 1.0
    return vec


def encode_obs(
    hole_cards: list[str],
    board: list[str],
    street: int,
    street_last_bet_to: float,
    total_last_bet_to: float,
    last_bet_size: float,
    client_pos: int,
    legal_mask: list[bool],
) -> list[float]:
    hole = encode_cards(hole_cards, 2)
    board_vec = encode_cards(board, 5)
    street_vec = [0.0] * NUM_STREETS
    if 0 <= street < NUM_STREETS:
        street_vec[street] = 1.0

    scalars = [
        street_last_bet_to / STACK_SIZE,
        total_last_bet_to / STACK_SIZE,
        last_bet_size / STACK_SIZE,
        float(client_pos),
        float(any(legal_mask)),
    ]
    return hole + board_vec + street_vec + scalars + [float(x) for x in legal_mask]


OBS_DIM = 52 + 52 + NUM_STREETS + 5 + NUM_ACTIONS


def build_obs_from_slumbot_state(state: dict, legal_mask: list[bool]) -> list[float]:
    """从 slumbot.com API 响应构造观测（评估阶段使用）。"""
    parsed = state.get("_parsed")
    if parsed is None:
        from .parse_action import parse_action

        parsed = parse_action(state.get("action", ""))
    return encode_obs(
        hole_cards=state.get("hole_cards") or [],
        board=state.get("board") or [],
        street=parsed.get("st", 0),
        street_last_bet_to=parsed.get("street_last_bet_to", 0),
        total_last_bet_to=parsed.get("total_last_bet_to", 0),
        last_bet_size=parsed.get("last_bet_size", 0),
        client_pos=state.get("client_pos", 0),
        legal_mask=legal_mask,
    )


def build_obs_from_local_state(state: dict, legal_mask: list[bool]) -> list[float]:
    """从 LocalHoldemEnv 观测构造向量（本地训练使用）。"""
    return encode_obs(
        hole_cards=state["hero_hole"],
        board=state["board"],
        street=state["street"],
        street_last_bet_to=state["street_last_bet_to"],
        total_last_bet_to=state["total_last_bet_to"],
        last_bet_size=state["last_bet_size"],
        client_pos=state["hero_pos"],
        legal_mask=legal_mask,
    )
