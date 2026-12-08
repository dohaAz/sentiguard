from src.data.simulate import load_state, next_lot, save_state


def test_prochain_lot():
    assert next_lot({"last_lot": 0}, 8) == 1
    assert next_lot({"last_lot": 7}, 8) == 8


def test_flux_termine():
    assert next_lot({"last_lot": 8}, 8) is None


def test_etat_absent_puis_sauvegarde(tmp_path):
    f = tmp_path / "state.json"
    assert load_state(f) == {"last_lot": 0}
    save_state({"last_lot": 3}, f)
    assert load_state(f) == {"last_lot": 3}
