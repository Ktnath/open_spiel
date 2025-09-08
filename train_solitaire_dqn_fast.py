# train_solitaire_dqn_fast.py
# Version "rapide" + prior mieux exploité :
# - Réseau léger (1024 -> 128 -> 128)
# - TRAIN_EVERY pour réduire le coût CPU
# - Évals courtes
# - Prior "qualité" :
#     (1) exploration ε-biaisée par le prior (softmax, temp=0.55)
#     (2) bonus de shaping sur coups à haut prior (0.08)
#     (3) prior aussi dans la cible (Double DQN) après warm-up
#     (4) mise à jour douce (Polyak) du réseau cible

import os, csv, json, random, time
from collections import deque, namedtuple
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import pyspiel
from open_spiel.python import rl_environment
from open_spiel.python.rl_environment import TimeStep

# ----------------------
# Hyperparamètres
# ----------------------
GAME            = "solitaire"
SEED            = 0

EPISODES        = 5000
MAX_STEPS       = 40_000      # cap global (utile si une partie traîne)
GAMMA           = 0.99

# Réseau / optimisation (plus léger)
FEATURE_DIM     = 1024        # au lieu de 4096
LR              = 1e-3
BATCH_SIZE      = 64          # au lieu de 128
REPLAY_CAP      = 150_000
START_LEARN     = 2_000       # plus tôt
TARGET_SYNC     = 0           # 0 = on désactive les syncs dures; on passe en Polyak
GRAD_CLIP       = 5.0

# Optimiser tous les N pas d'environnement (gros gain temps CPU)
TRAIN_EVERY     = 4           # 1 backprop tous les 4 steps
OPT_STEPS       = 1           # nb de pas d'optimisation quand on entraîne

# Epsilon
EPS_START       = 1.0
EPS_END         = 0.05
EPS_DECAY_STEPS = 200_000

# Reward shaping (optionnel)
USE_SHAPING     = True
STEP_PENALTY    = 0.05

# Petit bonus de shaping pour coups "qualité" (prior élevé)
PRIOR_BONUS_BETA = 0.08    # renforcé (0.03–0.10 recommandé)

# Logs / Eval
LOG_EVERY       = 50
FAST_EVAL       = True
EVAL_EP         = 3 if FAST_EVAL else 10
MAX_EVAL_STEPS  = 200
DO_RANDOM_BASELINE = False
CSV_PATH        = "solitaire_dqn_fast_log.csv"
CKPT_PATH       = "solitaire_dqn_fast_ckpt.pt"

# -------- Prior d'actions (qualité) --------
USE_ACTION_PRIOR   = True
PRIOR_JSON         = "prior_type_quality.json"
PRIOR_TOPK         = 24            # plus serré
LEGAL_SAMPLE_MAX   = 32            # plus serré
LAMBDA_PRIOR       = 0.0

PREFER_TYPES       = {"Foundation", "Reveal", "PileStack", "PileStackReveal"}
AVOID_IF_PREFER    = {"DeckPile", "DeckStack"}
TYPE_REWEIGHT      = {
    "DeckPile": 0.9, "DeckStack": 1.0, "StackPile": 0.6,
    "Reveal": 1.2, "PileStack": 1.3, "PileStackReveal": 1.3,
    "Foundation": 1.5, "Other": 0.8
}

# Appliquer le prior dans la cible (Double DQN) seulement après warm-up :
PRIOR_ON_TARGET_AFTER = 160_000  # step global après lequel on restreint par candidats

# ----------------------
# Seeds & device & threads
# ----------------------
rng = np.random.default_rng(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cpu")

# Limite les threads Torch pour éviter la contention CPU
try:
    torch.set_num_threads(min(2, os.cpu_count() or 2))
    torch.set_num_interop_threads(1)
except Exception:
    pass

# ----------------------
# Environnement + Game
# ----------------------
env = rl_environment.Environment(GAME, include_full_state=True)
NUM_ACTIONS = env.action_spec()["num_actions"]
GAME_OBJ = pyspiel.load_game(GAME)

# ----------------------
# Prior: chargement
# ----------------------
try:
    PRIOR_TYPE = json.load(open(PRIOR_JSON, "r", encoding="utf-8"))
    if not isinstance(PRIOR_TYPE, dict):
        PRIOR_TYPE = {}
except Exception:
    PRIOR_TYPE = {}
    print(f"[WARN] Prior JSON '{PRIOR_JSON}' introuvable/illisible. Le prior sera ignoré.")

# ----------------------
# CACHE: action_id -> type
# ----------------------
def _type_from_string(s: str) -> str:
    s = s.lower()
    if "reveal" in s or "flip" in s: return "Reveal"
    if "stock" in s or "deal" in s or "draw" in s:
        if "foundation" in s or "stack" in s: return "DeckStack"
        return "DeckPile"
    if "->" in s and ("foundation" in s or "to foundation" in s): return "PileStack"
    if "foundation" in s and "->" in s: return "StackPile"
    if "foundation" in s: return "Foundation"
    return "Other"

ACTION_STRINGS = [GAME_OBJ.action_to_string(0, a) for a in range(NUM_ACTIONS)]
ACTION_TYPES   = [_type_from_string(s) for s in ACTION_STRINGS]

def classify_os_action(a: int, player: int = 0) -> str:
    return ACTION_TYPES[a] if 0 <= a < NUM_ACTIONS else "Other"

def prior_score_of(a: int) -> float:
    t = classify_os_action(a)
    base = float(PRIOR_TYPE.get(t, 0.0)) if PRIOR_TYPE else 0.0
    mult = float(TYPE_REWEIGHT.get(t, 1.0))
    return base * mult

# ----------------------
# Construction du sous-ensemble candidat
# ----------------------
def candidate_subset_from(legal: list[int]) -> list[int]:
    if not legal:
        return []
    cats = {a: classify_os_action(a) for a in legal}
    prefer = [a for a, t in cats.items() if t in PREFER_TYPES]

    if prefer:
        # retire explicitement Deck* si on a des coups préférés
        pool = [a for a in prefer if cats[a] not in AVOID_IF_PREFER]
        if not pool:
            pool = prefer[:]  # garde au moins les préférés
    else:
        non_avoid = [a for a in legal if cats[a] not in AVOID_IF_PREFER]
        pool = non_avoid if non_avoid else legal

    if USE_ACTION_PRIOR and PRIOR_TYPE:
        ranked = sorted(pool, key=prior_score_of, reverse=True)
        topk = ranked[:PRIOR_TOPK]
        rest = [x for x in pool if x not in topk]
        need = max(0, LEGAL_SAMPLE_MAX - len(topk))
        fill = random.sample(rest, min(need, len(rest))) if need and rest else []
        cands = (topk + fill) if (topk or fill) else legal
    else:
        cands = pool if len(pool) <= LEGAL_SAMPLE_MAX else random.sample(pool, LEGAL_SAMPLE_MAX)
    return cands if cands else (legal[:1])

def candidate_mask_from_m2(m2_np: np.ndarray) -> np.ndarray:
    B, A = m2_np.shape
    out = np.zeros_like(m2_np, dtype=np.float32)
    for i in range(B):
        legal = np.nonzero(m2_np[i] > 0.5)[0].tolist()
        cands = candidate_subset_from(legal)
        if cands:
            out[i, cands] = 1.0
    return out

# ----------------------
# Helpers TimeStep
# ----------------------
def _extract_legal_actions_any(ts: TimeStep):
    la = getattr(ts, "legal_actions", None)
    if la is None:
        la = ts.observations.get("legal_actions", None)
    return la

def _normalize_legal_actions_for_obs(la):
    if la is None: return [[]]
    if isinstance(la, list):
        if not la: return [[]]
        if isinstance(la[0], list): return la
        if isinstance(la[0], (int, np.integer)): return [la]
    try: return [list(la)]
    except Exception: return [[]]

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

def state_vector(ts: TimeStep) -> np.ndarray:
    """Encodage FIXE (pad/tronc) plus court (=FEATURE_DIM)."""
    def _varlen_vector_from_obs(obs) -> np.ndarray:
        if "serialized_state" in obs:
            s = obs["serialized_state"]
            if isinstance(s, (bytes, bytearray)):
                arr = np.frombuffer(bytes(s), dtype=np.uint8).astype(np.float32) / 255.0
                return arr
            if isinstance(s, str):
                b = s.encode("utf-8")
                arr = np.frombuffer(b, dtype=np.uint8).astype(np.float32) / 255.0
                return arr
            try:
                arr = np.asarray(s)
                if np.issubdtype(arr.dtype, np.integer):
                    arr = np.clip(arr, 0, 255).astype(np.uint8).astype(np.float32) / 255.0
                else:
                    arr = arr.astype(np.float32)
                return arr.ravel()
            except Exception:
                b = str(s).encode("utf-8")
                arr = np.frombuffer(b, dtype=np.uint8).astype(np.float32) / 255.0
                return arr
        if "info_state" in obs and obs["info_state"]:
            return np.asarray(obs["info_state"][0], dtype=np.float32)
        b = str(obs).encode("utf-8")
        return np.frombuffer(b, dtype=np.uint8).astype(np.float32) / 255.0

    vec = _varlen_vector_from_obs(ts.observations)
    if vec.ndim != 1: vec = vec.ravel()
    out = np.zeros((FEATURE_DIM,), dtype=np.float32)
    n = min(FEATURE_DIM, vec.shape[0])
    out[:n] = vec[:n]
    return out

# ----------------------
# Réseau (plus petit)
# ----------------------
INPUT_DIM = FEATURE_DIM

class QNet(nn.Module):
    def __init__(self, in_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )
    def forward(self, x): return self.net(x)

policy_net = QNet(INPUT_DIM, NUM_ACTIONS).to(device)
target_net = QNet(INPUT_DIM, NUM_ACTIONS).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = torch.optim.Adam(policy_net.parameters(), lr=LR)

# ----------------------
# Replay Buffer
# ----------------------
Transition = namedtuple("Transition", ("s", "a", "r", "s2", "done", "legal_mask_s2"))

class Replay:
    def __init__(self, cap):
        self.cap = cap; self.buf = []; self.pos = 0
    def push(self, *args):
        if len(self.buf) < self.cap: self.buf.append(None)
        self.buf[self.pos] = Transition(*args)
        self.pos = (self.pos + 1) % self.cap
    def sample(self, bs):
        idxs = np.random.randint(0, len(self.buf), size=bs)
        batch = [self.buf[i] for i in idxs]
        return Transition(*zip(*batch))
    def __len__(self): return len(self.buf)

replay = Replay(REPLAY_CAP)
global_step = 0
_eval_force_zero = False

# ----------------------
# Schedules / ctx
# ----------------------
def epsilon_by_step(step):
    if step >= EPS_DECAY_STEPS: return EPS_END
    frac = step / float(EPS_DECAY_STEPS)
    return EPS_START + (EPS_END - EPS_START) * frac

@contextmanager
def greedy_eval_ctx():
    global _eval_force_zero
    _eval_force_zero = True
    try: yield
    finally: _eval_force_zero = False

# ----------------------
# Soft update (Polyak) du réseau cible
# ----------------------
def soft_update(tgt: nn.Module, src: nn.Module, tau: float = 0.005):
    with torch.no_grad():
        for tp, sp in zip(tgt.parameters(), src.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * sp.data)

# ----------------------
# Sélection d'action
# ----------------------
def select_action(state_vec: np.ndarray, legal: list[int]) -> int:
    global global_step, _eval_force_zero
    if not legal: return 0

    eps = 0.0 if _eval_force_zero else epsilon_by_step(global_step)
    if rng.random() < eps:
        # Exploration biaisée par le prior (softmax, plus "pointue")
        if USE_ACTION_PRIOR and PRIOR_TYPE:
            scores = np.array([prior_score_of(a) for a in legal], dtype=np.float32)
            temp = 0.55  # <=== plus "focalisé" qu'avant
            z = np.exp(scores / max(1e-6, temp))
            p = z / z.sum() if z.sum() > 0 else np.ones_like(z) / len(z)
            return int(rng.choice(legal, p=p))
        else:
            return int(random.choice(legal))

    # Exploitation : restreindre au sous-ensemble candidat
    cands = candidate_subset_from(legal)

    with torch.no_grad():
        x = torch.from_numpy(state_vec).to(device).float().unsqueeze(0)  # [1,D]
        q = policy_net(x)[0]                                            # [A]
        mask = torch.full((NUM_ACTIONS,), float("-inf"), device=device)
        mask[cands] = 0.0

        # Optionnel : boost par prior (désactivé via LAMBDA_PRIOR=0)
        if LAMBDA_PRIOR > 0.0 and PRIOR_TYPE:
            boost = torch.zeros_like(q)
            if cands:
                boost[cands] = torch.tensor([prior_score_of(a) for a in cands],
                                            device=device, dtype=boost.dtype)
            q = q + LAMBDA_PRIOR * boost

        q_masked = q + mask
        return int(torch.argmax(q_masked).item())

# ----------------------
# Optimisation
# ----------------------
def optimize():
    if len(replay) < max(BATCH_SIZE, START_LEARN): return
    for _ in range(OPT_STEPS):
        batch = replay.sample(BATCH_SIZE)
        s   = torch.from_numpy(np.stack(batch.s)).to(device).float()
        a   = torch.tensor(batch.a, device=device, dtype=torch.long)
        r   = torch.tensor(batch.r, device=device, dtype=torch.float32)
        s2  = torch.from_numpy(np.stack(batch.s2)).to(device).float()
        dn  = torch.tensor(batch.done, device=device, dtype=torch.float32)
        m2  = torch.from_numpy(np.stack(batch.legal_mask_s2)).to(device).float()  # [B,A]

        q = policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Prior dans la cible après warm-up
            if (global_step >= PRIOR_ON_TARGET_AFTER) and (USE_ACTION_PRIOR and PRIOR_TYPE):
                m2_np = m2.cpu().numpy()
                m2cand_np = candidate_mask_from_m2(m2_np)              # [B, A]
                m2_eff = torch.from_numpy(m2cand_np).to(device).float() * m2
            else:
                m2_eff = m2

            q_next_policy = policy_net(s2) + (m2_eff - 1.0) * 1e9      # -1e9 actions interdites
            a_star = q_next_policy.argmax(dim=1)                        # [B]
            q_next_target = target_net(s2).gather(1, a_star.unsqueeze(1)).squeeze(1)
            target = r + (1.0 - dn) * GAMMA * q_next_target

        loss = F.smooth_l1_loss(q, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy_net.parameters(), GRAD_CLIP)
        optimizer.step()

        # Mise à jour douce du réseau cible
        soft_update(target_net, policy_net, tau=0.005)

# ----------------------
# Boucles train / éval
# ----------------------
def run_episode_train(ep_idx: int, seed=None):
    global global_step
    if seed is not None:
        np.random.seed(seed); random.seed(seed)

    ts = env.reset(); ts = ensure_rewards(ts, env.num_players)
    total_return, steps = 0.0, 0
    s_vec = state_vector(ts)

    while not ts.last() and steps < MAX_STEPS:
        legal = get_legal_list(ts)
        a = select_action(s_vec, legal)

        ts2 = env.step([a]); ts2 = ensure_rewards(ts2, env.num_players)
        r_raw = float(ts2.rewards[0])

        # --- Reward shaping : pénalité par pas + petit bonus prior ---
        pb = prior_score_of(a) if (USE_ACTION_PRIOR and PRIOR_TYPE) else 0.0
        pb = float(np.clip(pb, 0.0, 1.0))
        r = r_raw - (STEP_PENALTY if USE_SHAPING else 0.0) + PRIOR_BONUS_BETA * pb

        total_return += r_raw

        s2_vec = state_vector(ts2)
        done = 1.0 if ts2.last() else 0.0

        legal2 = get_legal_list(ts2)
        mask2 = np.zeros((NUM_ACTIONS,), dtype=np.float32)
        if legal2: mask2[legal2] = 1.0

        replay.push(s_vec, a, r, s2_vec, done, mask2)

        # Optimise 1x toutes les TRAIN_EVERY étapes
        if (global_step % TRAIN_EVERY) == 0:
            optimize()

        # (Sync dure désactivée : TARGET_SYNC=0)
        if TARGET_SYNC > 0 and (global_step % TARGET_SYNC == 0) and global_step > 0:
            target_net.load_state_dict(policy_net.state_dict())

        ts = ts2; s_vec = s2_vec
        steps += 1; global_step += 1

    return total_return, steps

def run_episode_eval(seed=None):
    if seed is not None:
        np.random.seed(seed); random.seed(seed)
    ts = env.reset(); ts = ensure_rewards(ts, env.num_players)
    total_return, steps = 0.0, 0
    with greedy_eval_ctx():
        while not ts.last() and steps < MAX_EVAL_STEPS:
            s_vec = state_vector(ts)
            legal = get_legal_list(ts)
            a = select_action(s_vec, legal)
            ts = env.step([int(a)]); ts = ensure_rewards(ts, env.num_players)
            total_return += ts.rewards[0]; steps += 1
    return total_return, steps

def eval_random(n=EVAL_EP, seed_base=SEED+20_000):
    if not DO_RANDOM_BASELINE: return 0.0, 0.0
    rets = []
    for k in range(n):
        np.random.seed(seed_base+k); random.seed(seed_base+k)
        ts = env.reset(); ts = ensure_rewards(ts, env.num_players)
        total, steps = 0.0, 0
        while not ts.last() and steps < MAX_EVAL_STEPS:
            legal = get_legal_list(ts)
            a = random.choice(legal) if legal else 0
            ts = env.step([a]); ts = ensure_rewards(ts, env.num_players)
            total += ts.rewards[0]; steps += 1
        rets.append(total)
    rets = np.array(rets, float)
    return float(rets.mean()), float(rets.std(ddof=1) if n > 1 else 0.0)

def save_ckpt(path=CKPT_PATH):
    torch.save({
        "policy": policy_net.state_dict(),
        "target": target_net.state_dict(),
        "opt": optimizer.state_dict(),
        "input_dim": FEATURE_DIM,
        "num_actions": NUM_ACTIONS,
        "global_step": global_step
    }, path)

# ----------------------
# Logs & training
# ----------------------
with open(CSV_PATH, "w", newline="") as f:
    csv.writer(f).writerow(["episode","train_return","train_steps",
                            "eval_mean","eval_std","eval_avg_len",
                            "epsilon","buffer","gstep","steps_per_sec"])

ma = deque(maxlen=20)

if USE_ACTION_PRIOR and PRIOR_TYPE:
    top_prior = sorted(PRIOR_TYPE.items(), key=lambda x: -x[1])[:8]
    print("[PRIOR] top:", top_prior)

t0 = time.time()
for ep in range(1, EPISODES+1):
    t_ep0 = time.time()
    ret, steps = run_episode_train(ep, seed=SEED+ep)
    ma.append(ret)

    if ep % LOG_EVERY == 0:
        # Évaluation greedy (ultra courte)
        eval_rets, eval_lens = [], []
        for k in range(EVAL_EP):
            r, l = run_episode_eval(seed=SEED+10_000+k)
            eval_rets.append(r); eval_lens.append(l)
        eval_rets = np.array(eval_rets, float)
        eval_lens = np.array(eval_lens, int)
        eval_mean = float(eval_rets.mean())
        eval_std  = float(eval_rets.std(ddof=1) if EVAL_EP>1 else 0.0)
        eval_len  = int(eval_lens.mean())

        rand_mean, rand_std = eval_random()

        eps_now = epsilon_by_step(global_step)
        dt = time.time() - t_ep0
        sps = steps / max(1e-6, dt)
        print(f"[Ep {ep:5d}] train_ret={ret:.0f} (MA{len(ma)}={np.mean(ma):.0f}) "
              f"steps={steps} | eval={eval_mean:.0f}±{eval_std:.0f} len={eval_len} "
              f"| eps={eps_now:.3f} | buf={len(replay)} | gstep={global_step} | {sps:.1f} steps/s")

        with open(CSV_PATH, "a", newline="") as f:
            csv.writer(f).writerow([
                ep, f"{ret:.1f}", steps,
                f"{eval_mean:.1f}", f"{eval_std:.1f}", eval_len,
                f"{eps_now:.4f}", len(replay), global_step, f"{sps:.2f}"
            ])

    if ep % 1000 == 0:
        save_ckpt()
