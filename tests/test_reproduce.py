from pathlib import Path

import pytest
import yaml

from nrsim.cli import main
from nrsim.config import load_config
from nrsim.experiments import EXPERIMENTS
from nrsim.reproduce import load_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "figures.yaml"


def test_manifest_covers_every_config_and_readme_figure():
    root, entries = load_manifest(MANIFEST)
    assert root == ROOT
    listed = {Path(e["config"]).name for e in entries}
    assert listed == {p.name for p in (ROOT / "configs").glob("*.yaml")}
    for e in entries:
        assert load_config(ROOT / e["config"])["experiment"] in EXPERIMENTS
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for e in entries:
        for dst in e["figures"].values():
            assert f"docs/figures/{dst}" in readme, dst
            assert (ROOT / "docs" / "figures" / dst).exists(), dst


def test_missing_config_is_reported(tmp_path):
    (tmp_path / "docs").mkdir()
    bad = tmp_path / "docs" / "figures.yaml"
    bad.write_text(yaml.safe_dump([{"config": "configs/nope.yaml", "figures": {}}]))
    with pytest.raises(FileNotFoundError):
        load_manifest(bad)


def test_quick_reproduce_of_one_experiment(tmp_path):
    assert main(["reproduce", "--manifest", str(MANIFEST), "--quick", "--only", "awgn_ber",
                 "--out", str(tmp_path), "-j", "1"]) == 0
    assert (tmp_path / "awgn_ber" / "ber_awgn.png").exists()


@pytest.mark.slow
def test_quick_reproduce_of_everything(tmp_path):
    assert main(["reproduce", "--manifest", str(MANIFEST), "--quick", "--out", str(tmp_path)]) == 0
