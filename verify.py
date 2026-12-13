"""Compare the generated circuits with the published diagram signatures."""

import json
from pathlib import Path

from tree import names

out = Path("out")
assert len(names) == len(set(names)) == 35
assert (out / "diagram-shapes.txt").read_text() == Path(
    "docs/diagram-shapes.txt"
).read_text()
for k in names:
    msg = json.loads(
        (out / (k + ".html"))
        .read_text()
        .split('id="tsncd-embedded-message">')[1]
        .split("</script>")[0]
    )
    for info in msg["auxiliary"]["blocks"].values():
        for ref in info["references"]:
            if ref["label"] == "Open diagram":
                assert ref["url"][:-5] in names
            else:
                assert ref["url"].startswith("https://github.com/Biohub/")
    for row in msg["auxiliary"]["legend"]:
        dim = dict(
            m=2560, h=40, d=64, v=64, f=6912, r=32, k=64, c=16384, q=7680, w=13824
        ).get(row["text"])
        assert dim == row["size"], (k, row)
assert len(json.loads(Path("docs/variants.json").read_text())) == 33
print("Verified 35 signatures, axis sizes and references.")
