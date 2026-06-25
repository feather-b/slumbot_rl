"""本地 Heads-Up No-Limit Hold'em 环境（盲注/筹码与 Slumbot 一致）。

设计要点:
  - 用 action_str 累积 Slumbot 格式动作，parse_action 驱动局面推进
  - hero 用离散 action_id，对手用简单 baseline (calling_station / random)
  - reward 以 BB 为单位的净盈利，供 REINFORCE 等算法训练

注意: 本地摊牌用简化牌力比较，仅用于快速采样；最终效果以 eval_slumbot 为准。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .action_mapping import action_id_to_incr, legal_action_mask_from_parsed
from .config import BIG_BLIND, SMALL_BLIND
from .parse_action import parse_action


def _make_deck() -> list[str]:
    deck = [f"{r}{s}" for r in "23456789TJQKA" for s in "cdhs"]
    random.shuffle(deck)
    return deck


def _rank_value(rank: str) -> int:
    return "23456789TJQKA".index(rank) + 2


def _hand_strength(cards: list[str]) -> tuple:
    """简化牌力：取最大 5 张点数排序，不做完整成牌判定。"""
    ranks = sorted((_rank_value(c[0]) for c in cards), reverse=True)
    return tuple(ranks[:5])


@dataclass
class LocalHoldemEnv:
    hero_pos: int = 0
    villain_policy: str = "calling_station"
    deck: list[str] = field(default_factory=list)
    hole: list[list[str]] = field(default_factory=lambda: [[], []])
    board: list[str] = field(default_factory=list)
    action_str: str = ""
    total_contrib: list[int] = field(default_factory=lambda: [0, 0])
    street_contrib: list[int] = field(default_factory=lambda: [0, 0])
    folded: list[bool] = field(default_factory=lambda: [False, False])
    hand_done: bool = False
    reward: float = 0.0

    def reset(self, hero_pos: Optional[int] = None) -> dict:
        """重置一手牌；若 hero 不是当前行动位，会自动让对手先行动。"""
        self.hero_pos = random.randint(0, 1) if hero_pos is None else hero_pos
        self.deck = _make_deck()
        self.hole = [[self.deck.pop(), self.deck.pop()], [self.deck.pop(), self.deck.pop()]]
        self.board = []
        self.action_str = ""
        # 与 parse_action("") 等价的盲注状态
        self.total_contrib = [SMALL_BLIND, BIG_BLIND]
        self.street_contrib = [SMALL_BLIND, BIG_BLIND]
        self.folded = [False, False]
        self.hand_done = False
        self.reward = 0.0
        self._advance_villain()
        return self._obs()

    def step(self, action_id: int) -> tuple[dict, float, bool, dict]:
        """hero 执行离散动作，对手自动回应，直到再次轮到 hero 或手牌结束。"""
        if self.hand_done:
            raise RuntimeError("hand already finished")

        parsed = parse_action(self.action_str)
        mask = legal_action_mask_from_parsed(parsed)
        if not mask[action_id]:
            return self._obs(), -1.0, True, {"error": "illegal_action"}

        self._apply_incr(action_id_to_incr(action_id, parsed), actor=self.hero_pos)
        if self.hand_done:
            return self._obs(), self.reward, True, {}
        self._advance_villain()
        return self._obs(), self.reward if self.hand_done else 0.0, self.hand_done, {}

    def _parsed(self) -> dict:
        return parse_action(self.action_str)

    def _actor(self) -> int:
        return self._parsed().get("pos", -1)

    def _apply_incr(self, incr: str, actor: int) -> None:
        self.action_str += incr
        parsed = parse_action(self.action_str)
        if "error" in parsed:
            self.hand_done = True
            self.reward = -5.0
            return

        if incr == "f":
            self.folded[actor] = True
            self._finish(winner=1 - actor)
            return

        if incr == "c":
            to_call = parsed["street_last_bet_to"] - self.street_contrib[actor]
            self.street_contrib[actor] += to_call
            self.total_contrib[actor] += to_call

        if incr.startswith("b"):
            new_street_to = int(incr[1:])
            add = new_street_to - self.street_contrib[actor]
            self.street_contrib[actor] = new_street_to
            self.total_contrib[actor] += add

        if parsed["pos"] == -1:
            self._finish_showdown()
            return

        # 新一条街开始：重置本街投入并发公共牌
        if parsed["street_last_bet_to"] == 0 and parsed["last_bet_size"] == 0 and parsed["st"] > 0:
            self.street_contrib = [0, 0]
            self._deal_board(parsed["st"])

    def _deal_board(self, street: int) -> None:
        target = {1: 3, 2: 4, 3: 5}.get(street, len(self.board))
        while len(self.board) < target:
            self.board.append(self.deck.pop())

    def _finish(self, winner: int) -> None:
        pot = self.total_contrib[0] + self.total_contrib[1]
        hero_net = pot - self.total_contrib[self.hero_pos] if winner == self.hero_pos else -self.total_contrib[self.hero_pos]
        self.reward = hero_net / BIG_BLIND
        self.hand_done = True

    def _finish_showdown(self) -> None:
        while len(self.board) < 5:
            self.board.append(self.deck.pop())
        s0 = _hand_strength(self.hole[0] + self.board)
        s1 = _hand_strength(self.hole[1] + self.board)
        if s0 == s1:
            winner = random.randint(0, 1)
        else:
            winner = 0 if s0 > s1 else 1
        self._finish(winner)

    def _advance_villain(self) -> None:
        """对手连续行动直到轮到 hero 或牌局结束。"""
        while not self.hand_done:
            actor = self._actor()
            if actor < 0:
                self._finish_showdown()
                return
            if actor == self.hero_pos:
                return
            mask = legal_action_mask_from_parsed(self._parsed())
            action_id = self._villain_choose(mask)
            self._apply_incr(action_id_to_incr(action_id, self._parsed()), actor=actor)

    def _villain_choose(self, mask: list[bool]) -> int:
        legal = [i for i, ok in enumerate(mask) if ok]
        if not legal:
            return 1
        if self.villain_policy == "random":
            return random.choice(legal)
        # calling_station: 能 check/call 就不加注
        if 1 in legal:
            return 1
        return legal[0]

    def _obs(self) -> dict:
        parsed = self._parsed()
        mask = legal_action_mask_from_parsed(parsed)
        return {
            "hero_hole": list(self.hole[self.hero_pos]),
            "board": list(self.board),
            "street": parsed.get("st", 0),
            "street_last_bet_to": parsed.get("street_last_bet_to", 0),
            "total_last_bet_to": parsed.get("total_last_bet_to", 0),
            "last_bet_size": parsed.get("last_bet_size", 0),
            "hero_pos": self.hero_pos,
            "legal_mask": mask,
            "action_str": self.action_str,
            "hand_done": self.hand_done,
        }
