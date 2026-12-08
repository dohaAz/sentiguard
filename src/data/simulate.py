import argparse
import json
from pathlib import Path

import yaml

STATE_FILE = Path("stream_state.json")


def load_state(path=STATE_FILE):
    if not path.exists():
        return {"last_lot": 0}
    with open(path) as f:
        return json.load(f)


def save_state(state, path=STATE_FILE):
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


def next_lot(state, n_lots):
    """Numéro du prochain lot à faire arriver, ou None si le flux est terminé."""
    nxt = state["last_lot"] + 1
    return nxt if nxt <= n_lots else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--status", action="store_true", help="affiche l'état sans le modifier"
    )
    ap.add_argument("--reset", action="store_true", help="remet le flux à zéro")
    ap.add_argument(
        "--set", type=int, dest="set_lot", help="fixe le dernier lot arrivé"
    )
    a = ap.parse_args()

    with open("params.yaml") as f:
        n_lots = yaml.safe_load(f)["data"]["n_lots"]
    state = load_state()

    if a.status:
        print(f"Dernier lot arrivé : {state['last_lot']} / {n_lots}")
        return

    if a.reset:
        state = {"last_lot": 0}
    elif a.set_lot is not None:
        if not 0 <= a.set_lot <= n_lots:
            raise SystemExit(f"Le lot doit être compris entre 0 et {n_lots}.")
        state = {"last_lot": a.set_lot}
    else:
        lot = next_lot(state, n_lots)
        if lot is None:
            print("Flux terminé : tous les lots sont arrivés.")
            return
        state = {"last_lot": lot}
        print(f"Lot {lot} arrivé : data/lots/lot_{lot:02d}.parquet")

    save_state(state)
    print(f"Dernier lot arrivé : {state['last_lot']} / {n_lots}")


if __name__ == "__main__":
    main()
