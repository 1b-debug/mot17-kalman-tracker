import json
from copy import deepcopy

import pytest

from draw_recovery import render
from report_recovery import ROOT, replay


def test_summary_and_timeline():
    data = json.loads((ROOT / "results/recovery/summary.json").read_bytes())
    replay(data)
    image = render(data["eval"]["cases"])
    assert image == (ROOT / "results/recovery/timeline.svg").read_text(encoding="utf8")
    corrupt = deepcopy(data)
    corrupt["eval"]["gaps"]["COMBINED_SEQ"]["low_visibility"]["outcomes"]["base"][
        "same"
    ] += 1
    with pytest.raises(ValueError, match="unbalanced"):
        replay(corrupt)
