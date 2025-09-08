# fichier: train_solitaire_qlearning.py
import random, numpy as np
from open_spiel.python import rl_environment
from open_spiel.python.algorithms import tabular_qlearner

GAME_NAME   = "solitaire"
SEED        = 0
EPISODES    = 5000
MAX_STEPS   = 200_000   # garde-fou pour épisodes très longs
LOG_EVERY   = 100

rng = np.random.default_rng(SEED)
random.seed(SEED)

# Environnement (solo). include_full_state=True ne gêne pas QLearner.
env = rl_environment.Environment(GAME_NAME, include_full_state=True)
num_actions = env.action_spec()["num_actions"]

# Q-learning tabulaire (pas d’exploration custom ici : on prend les defaults du QLearner)
agent = tabular_qlearner.QLearner(
    player_id=0,
    num_actions=num_actions,
    step_size=0.05,         # LR
    discount_factor=0.99    # γ < 1 pour encourager des solutions plus courtes
    # selon ta version, tu peux aussi passer epsilon / epsilon_schedule si exposé
)

def run_episode(eval_mode=False, seed=None):
    """Joue un épisode complet. Renvoie (return_total, steps)."""
    if seed is not None:
        np.random.seed(seed); random.seed(seed)
    ts = env.reset()
    total_return, steps = 0.0, 0

    while not ts.last() and steps < MAX_STEPS:
        # En mode éval, on veut des actions ‘greedy’ (si l’API le permet)
        if hasattr(agent, "step"):
            action = agent.step(ts, is_evaluation=eval_mode).action if "is_evaluation" in agent.step.__code__.co_varnames else agent.step(ts).action
        else:
            action = agent.step(ts).action

        ts = env.step([action])          # avance l'environnement
        total_return += ts.rewards[0]    # cumule la récompense de cette transition
        steps += 1

    if not eval_mode:
        # Informe l'agent de la transition terminale (obligatoire pour bien ‘clore’ l’update)
        agent.step(ts)

    return total_return, steps, ts.last()

def evaluate(n_episodes=20):
    rets, lens = [], []
    for k in range(n_episodes):
        ret, steps, _ = run_episode(eval_mode=True, seed=SEED + 10_000 + k)
        rets.append(ret); lens.append(steps)
    rets = np.array(rets, float); lens = np.array(lens, int)
    return {
        "episodes": n_episodes,
        "mean_return": float(rets.mean()),
        "std_return": float(rets.std(ddof=1)) if n_episodes > 1 else 0.0,
        "min_return": float(rets.min()),
        "max_return": float(rets.max()),
        "mean_steps": float(lens.mean()),
    }

# Boucle d'entraînement + logs périodiques
for ep in range(1, EPISODES + 1):
    ret, steps, done = run_episode(eval_mode=False, seed=SEED + ep)
    if ep % LOG_EVERY == 0 or not done:
        stats = evaluate(n_episodes=10)
        print(f"[Ep {ep:5d}] train_return={ret:.1f} steps={steps} | "
              f"eval_mean={stats['mean_return']:.1f}±{stats['std_return']:.1f} "
              f"(min={stats['min_return']:.1f}, max={stats['max_return']:.1f}) "
              f"avg_len={stats['mean_steps']:.0f}")
