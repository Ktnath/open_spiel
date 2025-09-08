# fichier: train2.py
# Q-learning tabulaire sur "solitaire" (OpenSpiel) avec:
# - Patch rewards=None au reset
# - Évaluation 100% greedy (pas d'updates)
# - Décroissance epsilon
# - Baseline aléatoire (actions légales)
# - Logging CSV + stats périodiques

import csv
import random
from collections import deque
from contextlib import contextmanager

import numpy as np
from open_spiel.python import rl_environment
from open_spiel.python.algorithms import tabular_qlearner
from open_spiel.python.rl_environment import TimeStep

# ----------------------
# Hyperparamètres
# ----------------------
GAME        = "solitaire"
SEED        = 0
EPISODES    = 6000
MAX_STEPS   = 200_000
GAMMA       = 0.99
LR          = 0.02
LOG_EVERY   = 100
EVAL_EP     = 20
CSV_PATH    = "solitaire_q_v2_log.csv"

# ----------------------
# Seeds
# ----------------------
rng = np.random.default_rng(SEED)
random.seed(SEED)
np.random.seed(SEED)

# ----------------------
# Environnement & Agent
# ----------------------
env = rl_environment.Environment(GAME, include_full_state=True)
num_actions = env.action_spec()["num_actions"]

agent = tabular_qlearner.QLearner(
    player_id=0,
    num_actions=num_actions,
    step_size=LR,
    discount_factor=GAMMA
)

# ----------------------
# Helpers robustes
# ----------------------
def ensure_rewards(ts: TimeStep, n_players: int) -> TimeStep:
    """Certains resets renvoient rewards=None. On remplace par des zéros."""
    if getattr(ts, "rewards", None) is None:
        return TimeStep(
            step_type=ts.step_type,
            rewards=[0.0] * n_players,
            discounts=ts.discounts,
            observations=ts.observations,
        )
    return ts

def set_eps(a, val: float):
    """Compatibilité multi-versions pour régler epsilon."""
    try:
        if hasattr(a, "epsilon"):
            a.epsilon = float(val)
        if hasattr(a, "_epsilon"):
            a._epsilon = float(val)
    except Exception:
        pass

@contextmanager
def greedy_eval(a):
    """Force ε=0 durant le bloc (pour une évaluation 100% greedy)."""
    old = None
    if hasattr(a, "epsilon"):
        old = a.epsilon
    elif hasattr(a, "_epsilon"):
        old = a._epsilon
    set_eps(a, 0.0)
    try:
        yield
    finally:
        if old is not None:
            set_eps(a, old)

def agent_step(a, ts: TimeStep, eval_mode: bool = False):
    """Appelle step() en mode adéquat et évite l'update pendant l'éval."""
    ts = ensure_rewards(ts, env.num_players)
    try:
        # Versions récentes: step(..., is_evaluation=bool)
        return a.step(ts, is_evaluation=eval_mode)
    except TypeError:
        # Fallback: geler temporairement le learning rate pendant l'éval
        if eval_mode and hasattr(a, "_step_size"):
            old_lr = a._step_size
            a._step_size = 0.0
            out = a.step(ts)
            a._step_size = old_lr
            return out
        return a.step(ts)

def eps_schedule(ep: int) -> float:
    """Décroissance ε linéaire 0.20 -> 0.01 sur 3000 épisodes, puis 0.01."""
    if ep <= 3000:
        return 0.20 - (0.19 * ep / 3000.0)
    return 0.01

# ----------------------
# Épisodes train / eval
# ----------------------
def run_episode(eval_mode: bool = False, seed: int | None = None):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    ts = env.reset()
    ts = ensure_rewards(ts, env.num_players)

    total_return, steps = 0.0, 0
    while not ts.last() and steps < MAX_STEPS:
        action = agent_step(agent, ts, eval_mode=eval_mode).action
        ts = env.step([action])
        total_return += ts.rewards[0]
        steps += 1

    if not eval_mode:
        # Propager la transition terminale (certaines implémentations en ont besoin)
        ts = ensure_rewards(ts, env.num_players)
        agent_step(agent, ts, eval_mode=False)

    return total_return, steps

def evaluate(n: int = EVAL_EP, seed_base: int = SEED + 10_000):
    with greedy_eval(agent):
        rets, lens = [], []
        for k in range(n):
            ret, steps = run_episode(eval_mode=True, seed=seed_base + k)
            rets.append(ret)
            lens.append(steps)
    rets = np.array(rets, dtype=float)
    lens = np.array(lens, dtype=int)
    return float(rets.mean()), float(rets.std(ddof=1) if n > 1 else 0.0), int(lens.mean())

def eval_random(n: int = EVAL_EP, seed_base: int = SEED + 20_000):
    """Baseline aléatoire: choisit UNE action parmi les actions LÉGALES."""
    rets = []
    for k in range(n):
        np.random.seed(seed_base + k)
        random.seed(seed_base + k)
        ts = env.reset()
        ts = ensure_rewards(ts, env.num_players)
        total, steps = 0.0, 0
        while not ts.last() and steps < MAX_STEPS:
            legal = ts.observations["legal_actions"][0]
            a = random.choice(legal) if legal else 0
            ts = env.step([a])
            total += ts.rewards[0]
            steps += 1
        rets.append(total)
    rets = np.array(rets, dtype=float)
    return float(rets.mean()), float(rets.std(ddof=1) if n > 1 else 0.0)

# ----------------------
# Boucle d'entraînement
# ----------------------
# CSV header
with open(CSV_PATH, "w", newline="") as f:
    csv.writer(f).writerow([
        "episode",
        "train_return",
        "train_steps",
        "eval_mean",
        "eval_std",
        "eval_avg_len",
        "rand_mean",
        "rand_std",
        "epsilon",
    ])

ma = deque(maxlen=20)  # moving average du return d'entraînement

for ep in range(1, EPISODES + 1):
    set_eps(agent, eps_schedule(ep))
    ret, steps = run_episode(eval_mode=False, seed=SEED + ep)
    ma.append(ret)

    if ep % LOG_EVERY == 0:
        eval_mean, eval_std, eval_len = evaluate()
        rand_mean, rand_std = eval_random()
        print(
            f"[Ep {ep:5d}] train_ret={ret:.0f} "
            f"(MA{len(ma)}={np.mean(ma):.0f}) steps={steps} | "
            f"eval={eval_mean:.0f}±{eval_std:.0f} len={eval_len} | "
            f"rand={rand_mean:.0f}±{rand_std:.0f} | eps={eps_schedule(ep):.3f}"
        )
        with open(CSV_PATH, "a", newline="") as f:
            csv.writer(f).writerow([
                ep,
                f"{ret:.1f}",
                steps,
                f"{eval_mean:.1f}",
                f"{eval_std:.1f}",
                eval_len,
                f"{rand_mean:.1f}",
                f"{rand_std:.1f}",
                f"{eps_schedule(ep):.4f}",
            ])
