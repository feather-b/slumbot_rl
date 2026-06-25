"""Slumbot 兼容的扑克常量（与 slumbot.com API 规则一致）。"""

# 4 街：preflop / flop / turn / river
NUM_STREETS = 4
SMALL_BLIND = 50
BIG_BLIND = 100
STACK_SIZE = 20000  # 200BB
SLUMBOT_HOST = "slumbot.com"

# 离散动作 ID：本地训练与 Slumbot API 评估共用同一套编码
ACTION_FOLD = 0
ACTION_CHECK_CALL = 1
ACTION_MIN_RAISE = 2
ACTION_HALF_POT = 3
ACTION_POT = 4
ACTION_ALL_IN = 5
NUM_ACTIONS = 6

ACTION_NAMES = {
    ACTION_FOLD: "fold",
    ACTION_CHECK_CALL: "check_call",
    ACTION_MIN_RAISE: "min_raise",
    ACTION_HALF_POT: "half_pot",
    ACTION_POT: "pot",
    ACTION_ALL_IN: "all_in",
}

RANKS = "23456789TJQKA"
SUITS = "cdhs"
