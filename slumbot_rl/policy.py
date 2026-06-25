"""策略网络：MLP 输出 6 类动作 logits，推理时按 legal_mask 屏蔽非法动作。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NUM_ACTIONS
from .encoding import OBS_DIM


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, NUM_ACTIONS),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def choose_action(
        self,
        obs_vec: list[float],
        legal_mask: list[bool],
        epsilon: float = 0.0,
    ) -> int:
        """贪心或 epsilon-greedy 选动作（评估阶段 epsilon=0）。"""
        legal = [i for i, ok in enumerate(legal_mask) if ok]
        if not legal:
            return 1
        if epsilon > 0 and torch.rand(1).item() < epsilon:
            return legal[torch.randint(len(legal), (1,)).item()]

        with torch.no_grad():
            logits = self.forward(torch.tensor(obs_vec, dtype=torch.float32).unsqueeze(0))[0]
            masked = logits.clone()
            for i in range(NUM_ACTIONS):
                if not legal_mask[i]:
                    masked[i] = -1e9
            return int(torch.argmax(masked).item())

    def action_log_prob(self, obs_batch: torch.Tensor, actions: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """批量计算 log pi(a|s)，供 PPO 等算法扩展使用。"""
        logits = self.forward(obs_batch)
        logits = logits.masked_fill(~masks.bool(), -1e9)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(1, actions.view(-1, 1)).squeeze(1)


def save_policy(model: PolicyNet, path: str) -> None:
    torch.save(model.state_dict(), path)


def load_policy(path: str, device: str = "cpu") -> PolicyNet:
    model = PolicyNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
