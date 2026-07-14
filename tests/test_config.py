import json
from pathlib import Path

import numpy as np

from rccn_evolution.config import load_config, sha256_file
from rccn_evolution.seeds import stable_seed


def test_canonical_inputs_and_units():
    config = load_config(Path(__file__).parents[1] / "config" / "paper.json")
    verified = config.verify_inputs()

    assert verified["n_loops"] == 345
    assert verified["n_spins"] == 16384
    assert config.hours_to_steps(10) == 200
    assert config.hours_to_steps(1) == 20
    assert np.isclose(config.steps_to_hours(160), 8)


def test_stable_seed_is_label_based():
    assert stable_seed(20260714, "a", 1) == stable_seed(20260714, "a", 1)
    assert stable_seed(20260714, "a", 1) != stable_seed(20260714, "a", 2)


def test_paper_manifest_freezes_the_evolution_protocol():
    config = load_config(Path(__file__).parents[1] / "config" / "paper.json")
    config.verify_inputs()

    assert config.steps_per_hour == 20
    assert config.hours_to_steps(config.evolution.train_tw_hours) == 200
    assert [config.hours_to_steps(ta) for ta in config.tbl_ta_hours] == [
        20 * ta for ta in range(1, 9)
    ]
    assert config.evolution.cycles == 200
    assert config.evolution.bottleneck_size == 1000
    assert config.evolution.carrying_capacity == 50000
    assert config.evolution.mutation_rate == 5 / (50000 - 1000)
    assert config.rccn.equilibration_steps == 2000
    assert config.rccn.relaxation_steps == 4000
    assert (
        config.raw["legacy_semantics"]["antibiotic_interval"]
        == "0 <= lag_steps < ta_steps"
    )
    assert config.raw["documented_corrections"] == {
        "antibiotic_lower_boundary": "inclusive: zero-lag cells are killed"
    }


def test_data_manifest_matches_tracked_arrays():
    root = Path(__file__).parents[1]
    manifest = json.loads((root / "data" / "manifest.json").read_text())

    for filename, expected in manifest["files"].items():
        path = root / "data" / filename
        array = np.load(path)
        assert list(array.shape) == expected["shape"]
        assert str(array.dtype) == expected["dtype"]
        assert sha256_file(path) == expected["sha256"]
