"""Verify recorded actions and callback order, then recompute measured summaries."""
from pathlib import Path
import hashlib
import json
import statistics

root = Path(__file__).resolve().parent
data = root / "npu"
candidate = "fab05020c2dc2f192d8e289d58741d3dddca3f01"
prior = "beae41d166aea1e2a40af61c5273f626c99db126"
load = lambda f: json.loads(f.read_text())
assert hashlib.sha256((data / "input.png").read_bytes()).hexdigest() == load(data / "request.json")["input_sha256"]
results = {}
for name, revision, workers in (("candidate", candidate, [0, 1]), ("prior", prior, [2])):
    results[name] = {}
    for mode in ("constant", "has", "stream"):
        expected = "constant" if mode == "constant" else "has"
        baseline = load(data / "timed-2" / ("r0-" + expected + ".json"))["actions"]
        assert len(baseline) == 16 and all(len(row) == 10 for row in baseline)
        measured = []
        for worker in workers:
            folder = data / f"timed-{worker}"
            assert load(folder / "environment.json")["revision"] == revision
            for label in ["warmup-" + mode, mode + "-video", *(f"r{i}-{mode}" for i in range(6))]:
                row = load(folder / (label + ".json"))
                assert row["actions"] == baseline and len(row["transformer_end_ms"]) == 10
                events = row["events"]
                if mode == "stream":
                    assert [x["index"] for x in events] == list(range(16))
                    assert [x["action"] for x in events] == baseline
                    assert events[0]["ms"] == row["ttfa_ms"] < row["transformer_end_ms"][-1]
                else:
                    assert not events and row["ttfa_ms"] == row["wall_ms"]
                if label.startswith("r"):
                    measured.append(row)
            assert (folder / (mode + ".mp4")).read_bytes() == (data / "timed-2" / (expected + ".mp4")).read_bytes()
        metrics = {"n": len(measured)}
        for key in ("ttfa_ms", "sampler_ms", "drain_ms", "wall_ms", "peak_allocated_mib"):
            values = [r[key] for r in measured if r[key] is not None]
            if values:
                metrics[key] = {"p50": statistics.median(values), "max": max(values)}
        results[name][mode] = metrics
print(json.dumps(results, indent=2))
