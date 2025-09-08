# fichier: train3_v2.py
# Double Q-Learning pour OpenSpiel "solitaire"
# Ajouts vs train3.py :
# - Reward shaping optionnel (STEP_PENALTY)
# - LR décroissant (alpha_schedule)
# - Helpers TimeStep robustes conservés

import csv, random, pickle
from collections import deque, defaultdict
from contextlib import contextmanager

import numpy as np
from open_spiel.python import rl_environment
from open_spiel.python.rl_environment import TimeStep

# ----------------------
# Hyperparamètres
# ----------------------
GAME        = "solitaire"
SEED        = 0
EPISODES    = 6000
MAX_STEPS   = 80_000
GAMMA       = 0.99

# LR (alpha) avec décroissance
ALPHA_START = 0.05
ALPHA_END   = 0.01
ALPHA_DECAY_EP = 4000  # épisode où l'on atteint ALPHA_END

LOG_EVERY   = 100
EVAL_EP     = 20
CSV_PATH    = "solitaire_doubleq_v2_log.csv"
CKPT_PATH   = "doubleq_v2.pkl"

# Reward shaping (optionnel)
USE_SHAPING   = True
STEP_PENALTY  = 0.05   # pénalité par pas (n'affecte que l'apprentissage)

rng = np.random.default_rng(SEED)
random.seed(SEED)
np.random.seed(SEED)

env = rl_environment.Environment(GAME, include_full_state=True)
NUM_ACTIONS = env.action_spec()["num_actions"]

# ----------------------
# Utils robustes TimeStep (idem train3)
# ----------------------
def _extract_legal_actions_any(ts: TimeStep):
    la = getattr(ts, "legal_actions", None)
    if la is None:
        la = ts.observations.get("legal_actions", None)
    return la

def _normalize_legal_actions_for_obs(la):
    if la is None:
        return [[]]
    if isinstance(la, list):
        if not la:
            return [[]]
        if isinstance(la[0], list):
            return la
        if isinstance(la[0], (int, np.integer)):
            return [la]
    try:
        return [list(la)]
    except Exception:
        return [[]]

def ensure_rewards(ts: TimeStep, n_players: int) -> TimeStep:
    rewards = ts.rewards if ts.rewards is not None else [0.0] * n_players
    obs = dict(ts.observations) if isinstance(ts.observations, dict) else {"_raw_obs": ts.observations}
    la_any = _extract_legal_actions_any(ts)
    obs["legal_actions"] = _normalize_legal_actions_for_obs(la_any)
    return TimeStep(step_type=ts.step_type, rewards=rewards, discounts=ts.discounts, observations=obs)

def get_legal_list(ts: TimeStep):
    la = ts.observations.get("legal_actions", [[]])
    if isinstance(la, list) and la and isinstance(la[0], list):
        return la[0]
    return la if isinstance(la, list) else []

def state_key(ts: TimeStep):
    obs = ts.observations
    if "serialized_state" in obs:
        s = obs["serialized_state"]
        if isinstance(s, (bytes, bytearray)):
            return bytes(s)
        if isinstance(s, str):
            return ("ser_str", s)
        try:
            arr = np.asarray(s)
            if np.issubdtype(arr.dtype, np.integer):
                return bytes(np.clip(arr, 0, 255).astype(np.uint8).tolist())
            flat = arr.ravel()
            take = int(min(flat.size, 256))
            return ("ser_seq", tuple(map(float, flat[:take].tolist())), int(flat.size))
        except Exception:
            return ("ser_any", str(s))
    if "info_state" in obs and obs["info_state"]:
        return tuple(float(x) for x in obs["info_state"][0])
    return ("obs_str", str(obs))

@contextmanager
def greedy_eval(eps_box):
    old = eps_box[0]
    eps_box[0] = 0.0
    try:
        yield
    finally:
        eps_box[0] = old

def eps_schedule(ep: int) -> float:
    return 0.20 - (0.19 * min(ep, 3000) / 3000.0)

def alpha_schedule(ep: int) -> float:
    if ep >= ALPHA_DECAY_EP:
        return ALPHA_END
    frac = ep / float(ALPHA_DECAY_EP)
    return ALPHA_START + (ALPHA_END - ALPHA_START) * frac

# ----------------------
# Double Q-learning (tables sparse)
# ----------------------
Q1 = defaultdict(float)
Q2 = defaultdict(float)

def best_action_from_dict(QA: dict, legal: list[int]):
    if not legal:
        return 0, 0.0
    vals = [QA.get(a, 0.0) for a in legal]
    m = max(vals)
    cands = [a for a, v in zip(legal, vals) if v == m]
    a = random.choice(cands)
    return a, m

def choose_action(skey, legal, eps):
    if not legal:
        return 0
    if rng.random() < eps:
        return int(random.choice(legal))
    QA = {a: Q1[(skey, a)] + Q2[(skey, a)] for a in legal}
    a, _ = best_action_from_dict(QA, legal)
    return int(a)

def update_double_q(prev_key, a, r, next_ts, done, alpha):
    use_Q1 = (rng.random() < 0.5)
    Qa, Qb = (Q1, Q2) if use_Q1 else (Q2, Q1)
    if done:
        target = r
    else:
        legal_next = get_legal_list(next_ts)
        if not legal_next:
            target = r
        else:
            s2 = state_key(next_ts)
            vals_next = {a2: Qa[(s2, a2)] for a2 in legal_next}
            a_star, _ = best_action_from_dict(vals_next, legal_next)
            target = r + GAMMA * Qb[(s2, a_star)]
    key = (prev_key, int(a))
    Qa[key] = Qa[key] + alpha * (target - Qa[key])

# ----------------------
# Épisodes train / éval
# ----------------------
epsilon_box = [0.20]

def run_episode_train(ep_idx: int, seed=None):
    if seed is not None:
        np.random.seed(seed); random.seed(seed)

    ts = env.reset()
    ts = ensure_rewards(ts, env.num_players)
    total_return, steps = 0.0, 0
    skey = state_key(ts)
    alpha = alpha_schedule(ep_idx)

    while not ts.last() and steps < MAX_STEPS:
        legal = get_legal_list(ts)
        a = choose_action(skey, legal, epsilon_box[0])
        ts_next = env.step([a])
        ts_next = ensure_rewards(ts_next, env.num_players)

        r_raw = float(ts_next.rewards[0])
        # reward shaping (n’influence QUE l’apprentissage)
        r = r_raw - (STEP_PENALTY if USE_SHAPING else 0.0)

        total_return += r_raw
        update_double_q(skey, a, r, ts_next, ts_next.last(), alpha)

        ts = ts_next
        skey = state_key(ts)
        steps += 1

    return total_return, steps

def run_episode_eval(seed=None):
    if seed is not None:
        np.random.seed(seed); random.seed(seed)
    ts = env.reset(); ts = ensure_rewards(ts, env.num_players)
    total_return, steps = 0.0, 0
    with greedy_eval(epsilon_box):
        while not ts.last() and steps < MAX_STEPS:
            skey = state_key(ts)
            legal = get_legal_list(ts)
            if not legal:
                a = 0
            else:
                QA = {a: Q1[(skey, a)] + Q2[(skey, a)] for a in legal}
                a, _ = best_action_from_dict(QA, legal)
            ts = env.step([int(a)])
            ts = ensure_rewards(ts, env.num_players)
            total_return += ts.rewards[0]
            steps += 1
    return total_return, steps

def eval_random(n=EVAL_EP, seed_base=SEED+20_000):
    rets = []
    for k in range(n):
        np.random.seed(seed_base+k); random.seed(seed_base+k)
        ts = env.reset(); ts = ensure_rewards(ts, env.num_players)
        total, steps = 0.0, 0
        while not ts.last() and steps < MAX_STEPS:
            legal = get_legal_list(ts)
            a = random.choice(legal) if legal else 0
            ts = env.step([a]); ts = ensure_rewards(ts, env.num_players)
            total += ts.rewards[0]; steps += 1
        rets.append(total)
    rets = np.array(rets, float)
    return float(rets.mean()), float(rets.std(ddof=1) if n > 1 else 0.0)

def save_ckpt(path=CKPT_PATH):
    with open(path, "wb") as f:
        pickle.dump({"Q1": dict(Q1), "Q2": dict(Q2)}, f)

# ----------------------
# Boucle d'entraînement + logs
# ----------------------
with open(CSV_PATH, "w", newline="") as f:
    csv.writer(f).writerow(["episode","train_return","train_steps",
                            "eval_mean","eval_std","eval_avg_len",
                            "rand_mean","rand_std","epsilon","alpha"])

ma = deque(maxlen=20)

for ep in range(1, EPISODES+1):
    epsilon_box[0] = eps_schedule(ep)
    ret, steps = run_episode_train(ep, seed=SEED+ep)
    ma.append(ret)

    if ep % LOG_EVERY == 0:
        # Évaluation greedy
        eval_rets, eval_lens = [], []
        for k in range(EVAL_EP):
            r, l = run_episode_eval(seed=SEED+10_000+k)
            eval_rets.append(r); eval_lens.append(l)
        eval_rets = np.array(eval_rets, float)
        eval_lens = np.array(eval_lens, int)
        eval_mean = float(eval_rets.mean())
        eval_std  = float(eval_rets.std(ddof=1) if EVAL_EP>1 else 0.0)
        eval_len  = int(eval_lens.mean())

        # Baseline random
        rand_mean, rand_std = eval_random()

        alpha_now = alpha_schedule(ep)
        print(f"[Ep {ep:5d}] train_ret={ret:.0f} (MA{len(ma)}={np.mean(ma):.0f}) "
              f"steps={steps} | eval={eval_mean:.0f}±{eval_std:.0f} len={eval_len} "
              f"| rand={rand_mean:.0f}±{rand_std:.0f} | eps={epsilon_box[0]:.3f} | α={alpha_now:.3f}")

        with open(CSV_PATH, "a", newline="") as f:
            csv.writer(f).writerow([
                ep, f"{ret:.1f}", steps,
                f"{eval_mean:.1f}", f"{eval_std:.1f}", eval_len,
                f"{rand_mean:.1f}", f"{rand_std:.1f}",
                f"{epsilon_box[0]:.4f}", f"{alpha_now:.4f}"
            ])

    if ep % 1000 == 0:
        save_ckpt()
