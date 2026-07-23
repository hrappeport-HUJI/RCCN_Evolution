from pathlib import Path
import runpy


ROOT = Path(__file__).parents[1]
WORKFLOW = runpy.run_path(ROOT / "examples" / "evolve_wt_then_tbls.py")


def test_wt_stage_has_ancestor_three_candidates_and_comparison():
    commands = WORKFLOW["wt_commands"](
        ROOT / "config" / "paper.json", ROOT / "outputs" / "test", "cpu"
    )

    assert len(commands) == 5
    assert commands[0][5] == "aging"
    assert [command[5] for command in commands[1:4]] == ["evolve-wt"] * 3
    assert commands[-1][5] == "compare-wt"


def test_tbl_stage_has_40_evolutions_and_analysis():
    commands = WORKFLOW["tbl_commands"](
        ROOT / "config" / "paper.json",
        ROOT / "outputs" / "test",
        ROOT / "selected" / "dominant_J.npy",
        "cpu",
    )

    assert len(commands) == 42
    assert commands[0][5] == "aging"
    assert [command[5] for command in commands[1:41]] == ["evolve-tbl"] * 40
    assert commands[-1][5] == "analyze-tbl"
    assert sorted(
        {command[command.index("--ta-hours") + 1] for command in commands[1:41]}
    ) == [str(i) for i in range(1, 9)]
    assert sorted(
        {command[command.index("--replicate") + 1] for command in commands[1:41]}
    ) == [str(i) for i in range(1, 6)]


def test_tbl_stage_defaults_to_the_verified_nonaging_wt():
    config = WORKFLOW["load_config"](ROOT / "config" / "paper.json")
    parser = WORKFLOW["build_parser"]()
    args = parser.parse_args(["tbl"])

    assert args.wt_j is None
    assert config.nonaging_wt_j_path.name == "aa3_wt70_nonaging.npy"
