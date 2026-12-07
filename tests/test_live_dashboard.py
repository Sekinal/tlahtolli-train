"""Unit tests for the live training telemetry log parser."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tlahtolli_train.live_dashboard import parse_log

if TYPE_CHECKING:
    from pathlib import Path


def test_parse_log_cpt_sft_and_malformed_lines(tmp_path: Path) -> None:
    missing = parse_log(tmp_path / "does_not_exist.log")
    assert missing == {"steps": [], "vals": [], "tail": []}

    log_file = tmp_path / "run.log"
    lines = [
        '[frontier_cpt] Step-0 val: {"nah_all_nll": 4.52, "nah_all_ppl": 91.9}',
        (
            "step   20/1474 [STABLE] (0.02 ep) | loss=3.3494 | gn=2.02 | lr=5.08e-05 | "
            "32,945 tok/s ( 831.4 TF) | vram=145.8 GiB | ETA=54.2m"
        ),
        "[frontier_cpt] VAL step 250: {broken json",
        (
            "step   50/500 [MAIN] | loss=1.4200 | gn=0.85 | lr=3.50e-05 | "
            "18,500 real tok/s | ETA=9.5m"
        ),
        "[frontier_sft_v3] VAL step 200: val_sft=1.2345 (best=1.5000)",
    ]
    log_file.write_text("\n".join(lines), encoding="utf-8")
    parsed = parse_log(log_file)
    steps = parsed["steps"]
    vals = parsed["vals"]
    assert isinstance(steps, list)
    assert len(steps) == 2
    assert steps[0]["step"] == 20
    assert steps[0]["tok_s"] == 32945
    assert steps[1]["step"] == 50
    assert steps[1]["phase"] == "MAIN"
    assert isinstance(vals, list)
    assert len(vals) == 2
    assert vals[0]["step"] == 0
    assert vals[1]["step"] == 200
