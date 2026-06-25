"""解析 Slumbot action 字符串（逻辑来自官方 sample_api.py）。

action 示例:
  ""           -> 刚发盲注，pos=1 待行动
  "b200c/kk/"  -> 翻前加注到 200 后被跟注，翻牌双方 check
  "f"          -> 弃牌，pos=-1 表示手牌结束

返回字段:
  st                 当前街 (0=preflop)
  pos                下一个行动玩家 (0/1)，-1 表示结束
  street_last_bet_to 本街最高下注额
  total_last_bet_to  本手累计投入（用于算底池）
  last_bet_size      上一次加注的增量
  last_bettor        上一次下注的玩家
"""

from .config import BIG_BLIND, NUM_STREETS, SMALL_BLIND, STACK_SIZE


def parse_action(action: str) -> dict:
    st = 0
    # 空 action 表示盲注已下：SB=50, BB=100，BB 侧为 last_bettor
    street_last_bet_to = BIG_BLIND
    total_last_bet_to = BIG_BLIND
    last_bet_size = BIG_BLIND - SMALL_BLIND
    last_bettor = 0
    sz = len(action)
    pos = 1

    if sz == 0:
        return _result(st, pos, street_last_bet_to, total_last_bet_to, last_bet_size, last_bettor)

    check_or_call_ends_street = False
    i = 0
    while i < sz:
        if st >= NUM_STREETS:
            return {"error": "Unexpected error"}
        c = action[i]
        i += 1

        if c == "k":
            if last_bet_size > 0:
                return {"error": "Illegal check"}
            if check_or_call_ends_street:
                # 一条街内双方 check-check 或 bet-call 后，用 '/' 进入下一街
                if st < NUM_STREETS - 1 and i < sz:
                    if action[i] != "/":
                        return {"error": "Missing slash"}
                    i += 1
                if st == NUM_STREETS - 1:
                    pos = -1
                else:
                    pos = 0
                    st += 1
                    street_last_bet_to = 0
                check_or_call_ends_street = False
            else:
                pos = (pos + 1) % 2
                check_or_call_ends_street = True

        elif c == "c":
            if last_bet_size == 0:
                return {"error": "Illegal call"}
            if total_last_bet_to == STACK_SIZE:
                # 跟注 all-in：后续街可能无动作，直接摊牌
                if i != sz:
                    for _ in range(st, NUM_STREETS - 1):
                        if i == sz:
                            return {"error": "Missing slash (end of string)"}
                        if action[i] != "/":
                            return {"error": "Missing slash"}
                        i += 1
                    if i != sz:
                        return {"error": "Extra characters at end of action"}
                st = NUM_STREETS - 1
                pos = -1
                last_bet_size = 0
                return _result(st, pos, street_last_bet_to, total_last_bet_to, last_bet_size, last_bettor)

            if check_or_call_ends_street:
                if st < NUM_STREETS - 1 and i < sz:
                    if action[i] != "/":
                        return {"error": "Missing slash"}
                    i += 1
                if st == NUM_STREETS - 1:
                    pos = -1
                else:
                    pos = 0
                    st += 1
                    street_last_bet_to = 0
                check_or_call_ends_street = False
            else:
                pos = (pos + 1) % 2
                check_or_call_ends_street = True
            last_bet_size = 0
            last_bettor = -1

        elif c == "f":
            if last_bet_size == 0:
                return {"error": "Illegal fold"}
            if i != sz:
                return {"error": "Extra characters at end of action"}
            pos = -1
            return _result(st, pos, street_last_bet_to, total_last_bet_to, last_bet_size, last_bettor)

        elif c == "b":
            j = i
            while i < sz and action[i].isdigit():
                i += 1
            if i == j:
                return {"error": "Missing bet size"}
            try:
                new_street_last_bet_to = int(action[j:i])
            except ValueError:
                return {"error": "Bet size not an integer"}

            new_last_bet_size = new_street_last_bet_to - street_last_bet_to
            # remaining 必须用 street_last_bet_to（官方 sample_api 曾在此处出过错）
            remaining = STACK_SIZE - street_last_bet_to
            if last_bet_size > 0:
                min_bet_size = max(last_bet_size, BIG_BLIND)
            else:
                min_bet_size = BIG_BLIND
            min_bet_size = min(min_bet_size, remaining)
            if new_last_bet_size < min_bet_size:
                return {"error": "Bet too small"}
            max_bet_size = remaining
            if new_last_bet_size > max_bet_size:
                return {"error": "Bet too big"}

            last_bet_size = new_last_bet_size
            street_last_bet_to = new_street_last_bet_to
            total_last_bet_to += last_bet_size
            last_bettor = pos
            pos = (pos + 1) % 2
            check_or_call_ends_street = True
        else:
            return {"error": "Unexpected character in action"}

    return _result(st, pos, street_last_bet_to, total_last_bet_to, last_bet_size, last_bettor)


def _result(st, pos, street_last_bet_to, total_last_bet_to, last_bet_size, last_bettor):
    return {
        "st": st,
        "pos": pos,
        "street_last_bet_to": street_last_bet_to,
        "total_last_bet_to": total_last_bet_to,
        "last_bet_size": last_bet_size,
        "last_bettor": last_bettor,
    }


def hero_to_act(parsed: dict, client_pos: int) -> bool:
    """client_pos 与 parse_action 返回的 pos 一致时，轮到 hero 行动。"""
    return parsed.get("pos", -1) == client_pos


def hand_over(parsed: dict) -> bool:
    return parsed.get("pos", -1) == -1
