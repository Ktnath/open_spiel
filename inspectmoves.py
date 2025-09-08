# inspect_solitaire_moves.py
import argparse, random, pyspiel

def load_state():
    game = pyspiel.load_game("solitaire")
    return game, game.new_initial_state()

def advance_random(game, state, steps=0, seed=0):
    rng = random.Random(seed)
    for _ in range(steps):
        if state.is_terminal():
            state = game.new_initial_state()
        elif state.is_chance_node():
            a, _ = rng.choice(state.chance_outcomes())
            state.apply_action(int(a))
        else:
            legal = state.legal_actions()
            if not legal:
                break
            state.apply_action(rng.choice(legal))
    return state

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rand_steps", type=int, default=0, help="avance N pas aléatoires pour tomber sur un état non trivial")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    game, state = load_state()
    state = advance_random(game, state, steps=args.rand_steps, seed=args.seed)

    print("="*80)
    print("ETAT COURANT (OpenSpiel):")
    print(state)
    print("="*80)

    if state.is_terminal():
        print("Etat terminal: returns =", state.returns())
        return
    if state.is_chance_node():
        print("Noeud de hasard: pioche/déalt à jouer d'abord; outcomes:", state.chance_outcomes()[:5])
        return

    legal = state.legal_actions()
    print(f"{len(legal)} actions légales (IDs):", legal)
    print("-"*80)

    for a in legal:
        st2 = state.clone()
        st2.apply_action(a)
        print(f"\n=== ACTION id={a} ===")
        try:
            print("action_to_string:", game.action_to_string(state.current_player(), a))
        except Exception:
            pass
        print("\n[AVANT]")
        print(state)
        print("\n[APRES]")
        print(st2)

    print("\nNOTE: en OpenSpiel Klondike, le 'reveal' est un effet secondaire, pas une action autonome.")
    print("Vous ne verrez donc pas d'action nommée 'Reveal' ici.")

if __name__ == "__main__":
    main()
