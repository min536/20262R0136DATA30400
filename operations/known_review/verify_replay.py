"""Verify archived gate counts and the complete ordered candidate CSV."""
import argparse
import hashlib
import json
from pathlib import Path


SUBMITTED_SHA = "66379d41a2b93ca847579d7d41e78b86057b42e644d80352a6d0b45dddc3be6c"
EXPECTED_HITS = {"base": 3179, "base+csls": 3217, "new_nested": 3312, "new_nested+csls": 3334}
EXPECTED_GATE = {"delta": 117, "ci95": [93, 141], "W": 136, "L": 19}


def verify(run):
    log = (run / "c50.log").read_text().splitlines()
    tags = {}
    for line in log:
        tag, _, payload = line.partition(" ")
        if tag in {"CSLS_ON_TOP", "GATE_new+csls_vs_base+csls", "CAND_B_known_prior_csls"}:
            tags[tag] = json.loads(payload)
    hits = {key: tags["CSLS_ON_TOP"][key] for key in EXPECTED_HITS}
    gate = tags["GATE_new+csls_vs_base+csls"]
    csv_file = run / "cands/cand_B_known_prior_csls.csv"
    digest = hashlib.sha256(csv_file.read_bytes()).hexdigest()
    fmt = tags["CAND_B_known_prior_csls"]
    if hits != EXPECTED_HITS or gate != EXPECTED_GATE or digest != SUBMITTED_SHA:
        raise ValueError(f"Baseline mismatch: {hits=}, {gate=}, {digest=}")
    if log[-1] != "C50DONE" or not fmt["valid"] or fmt["rows"] != 19858:
        raise ValueError("Incomplete run or invalid prediction file")
    return {"hits": hits, "gate": gate, "csv_sha256": digest, "rows": fmt["rows"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(verify(parser.parse_args().run), indent=2))
