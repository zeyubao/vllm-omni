"""Check action-only HTTP jobs, replay records, callback sequences, video hashes and aggregate statistics."""
from pathlib import Path
import hashlib, json, statistics

root = Path(__file__).resolve().parent
model = "72466b8347b8ac40026d3106214d04724f0178f0"
stack = "68337e10d359aa2914e89fb19ca2e41c865c62fb"
def read(name):
    return json.loads((root / name).read_text())
def check_stream(events, rows):
    assert [e["index"] for e in events] == list(range(16))
    assert [e["action"] for e in events] == rows
def expected(mode):
    kind = "has" if mode == "stream" else mode
    return read("prior-model/r0-" + kind + ".json")["actions"]

assert hashlib.sha256((root / "input.png").read_bytes()).hexdigest() == read("request.json")["input_sha256"]
for group, sha in [("http11506", model), ("http11092", stack)]:
    assert read(group + "/worker.json")["revision"] == sha
    for mode in (["constant", "has", "stream"] if sha == stack else ["constant", "has"]):
        r = read(f"{group}/{mode}.json")
        assert r["job"]["id"] == r["created"]["id"] and r["job"]["status"] == "completed"
        assert "action-only " + r["job"]["id"] in (root / group / "worker-actions.txt").read_text()
        rows = r["job"]["action"]["data"]
        assert rows == expected(mode) and len(rows) == 16 and all(len(x) == 10 for x in rows)
        if mode == "stream":
            check_stream(r["events"], rows)
        else:
            assert not r["events"]
assert [int(x.split()[0]) for x in (root/"http11092/recipe-actions.txt").read_text().splitlines()] == list(range(16))
hashes = read("frames.json")
summary = {}
for name, sha, folders in [
    ("model", model, ["model"]), ("stack", stack, ["stack-a", "stack-b"]),
    ("prior-model", "49fd0a4de29e10c45f66e3dd9a6d6dd4aae04531", ["prior-model"]),
    ("prior-stack", "fab05020c2dc2f192d8e289d58741d3dddca3f01", ["prior-stack"]),
]:
    summary[name] = {}
    for mode in (["constant", "has", "stream"] if "stack" in name else ["constant", "has"]):
        measured = []
        for f in folders:
            assert read(f + "/environment.json")["revision"] == sha
            ref = "constant" if mode == "constant" else "has"
            assert hashes[f"{f}/{mode}-video.npy"] == hashes[f"prior-model/{ref}-video.npy"]
            assert (root/f/f"{mode}.mp4").read_bytes() == (root/"prior-model"/f"{ref}.mp4").read_bytes()
            for label in [f"warmup-{mode}",f"{mode}-video",*(f"r{i}-{mode}" for i in range(6))]:
                rec=read(f"{f}/{label}.json")
                assert rec["actions"] == expected(mode) and len(rec["transformer_end_ms"]) == 10
                if mode=="stream":
                    check_stream(rec["events"],rec["actions"])
                    assert rec["events"][0]["ms"] == rec["ttfa_ms"] < rec["transformer_end_ms"][-1]
                if label.startswith("r"):
                    measured.append(rec)
        metrics = {"n":len(measured)}
        for key in ["ttfa_ms","wall_ms","sampler_ms","drain_ms","peak_allocated_mib"]:
            vals=[row[key] for row in measured if row[key] is not None]
            if vals:
                metrics[key] = {"p50":statistics.median(vals),"max":max(vals)}
        summary[name][mode]=metrics
controls = {}
baseline = read("default/b29dddaef/r0-default.json")["actions"]
for rev in ("b29dddaef", "72466b834", "68337e10d"):
    folder = root / "default" / rev
    assert read(folder / "environment.json")["revision"].startswith(rev)
    assert (folder / "raw.sha256").read_bytes() == (root / "default/b29dddaef/raw.sha256").read_bytes()
    assert (folder / "default.mp4").read_bytes() == (root / "default/b29dddaef/default.mp4").read_bytes()
    times = []
    for i in range(6):
        record = read(folder / f"r{i}-default.json")
        assert record["actions"] == baseline and len(record["transformer_end_ms"]) == 10
        assert "policy_profile" not in record["options"] and "action_stream" not in record["options"]
        times.append(record["wall_ms"])
    controls[rev] = {"n": len(times), "full_call_p50_ms": statistics.median(times), "full_call_max_ms": max(times)}
summary["default_with_video"] = controls
print(json.dumps(summary,indent=2))
