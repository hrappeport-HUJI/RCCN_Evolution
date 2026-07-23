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
    assert config.hours_to_steps(12) == 180
    assert config.hours_to_steps(1) == 15
    assert np.isclose(config.steps_to_hours(120), 8)
    assert np.isclose(config.growth_rate_per_step, 2.0 / 15)
    assert (
        verified["aging_ancestor_j_sha256"]
        == "b8a78f098ff0d20ba261c70b5507224abdb839464604385ed97edf9fecefafa6"
    )
    assert (
        verified["nonaging_wt_j_sha256"]
        == "77372276954762ff56e89671ed69a731e569d4e42fc912b8cf7cc0123fbc7042"
    )


def test_stable_seed_is_label_based():
    assert stable_seed(20260714, "a", 1) == stable_seed(20260714, "a", 1)
    assert stable_seed(20260714, "a", 1) != stable_seed(20260714, "a", 2)


def test_paper_manifest_freezes_the_evolution_protocol():
    config = load_config(Path(__file__).parents[1] / "config" / "paper.json")
    config.verify_inputs()

    assert config.steps_per_hour == 15
    assert config.evolution.growth_rate_per_hour == 2.0
    assert config.raw["unit_conventions"]["growth_rate_conversion"] == (
        "growth_rate_per_step = growth_rate_per_hour / steps_per_hour"
    )
    assert np.isclose(
        config.growth_rate_per_step * config.steps_per_hour,
        config.evolution.growth_rate_per_hour,
    )
    assert config.hours_to_steps(config.evolution.train_tw_hours) == 180
    assert [config.hours_to_steps(ta) for ta in config.tbl_ta_hours] == [
        15 * ta for ta in range(1, 9)
    ]
    assert config.evolution.wt_cycles == 70
    assert config.evolution.tbl_cycles == 100
    assert config.evolution.bottleneck_size == 1000
    assert config.evolution.carrying_capacity == 50000
    assert config.evolution.mutation_rate == 5 / (50000 - 1000)
    assert config.rccn.equilibration_steps == 2000
    assert config.rccn.relaxation_steps == 4000
    assert config.tbl_replicates == 5
    assert config.aging_assay.n_realizations == 500
    assert config.aging_assay.bootstrap_replicates == 500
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
        if expected.get("zero_diagonal"):
            assert np.count_nonzero(np.diag(array)) == 0
