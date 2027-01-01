# SPDX-License-Identifier: Apache-2.0
"""Check the real benchmark, calibration and cost projection. No speed gate."""
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path("tools").resolve()))
import calibrate

SHAPES = {**{f"48x11/d{d}": (4800 * 11 - 30 * d) * 48 * 48 for d in (1, 3, 5)},
          "768x2048": 48 * 768 * 2048, "768x768": 48 * 768 * 768}
SAVED = json.loads(Path("docs/kernels.json").read_text())


def rates(output):
    lines = output.splitlines()
    assert lines[0].split() == ["shape", "threads", "MACs", "ns", "GMAC/s", "sum"]
    seen = {}
    checksums = {}
    for line in lines[1:]:
        shape, threads, count, ns, speed, total = line.split()
        assert int(count) == SHAPES[shape] and int(ns) > 0
        assert math.isclose(float(speed), int(count) / int(ns), rel_tol=1e-6)
        assert math.isfinite(float(total)) and float(total) != 0
        assert checksums.setdefault(shape, total) == total
        key = shape, int(threads)
        assert key not in seen
        seen[key] = float(speed)
    assert seen.keys() == {(s, t) for s in SHAPES for t in (1, 4)}
    return seen


def measure(binary, count):
    profile = calibrate.profile()
    samples = []
    with calibrate.probe() as probe:
        for _ in range(count):
            before = probe()
            output = subprocess.check_output([binary], text=True)
            after = probe()
            rates(output)
            samples.append(dict(before_ns=before, after_ns=after, output=output))
    best = min(min(s["before_ns"], s["after_ns"]) for s in samples)
    if profile == SAVED["calibration"]:
        best = min(best, SAVED["best_ns"])
    for s in samples:
        s["status"] = "valid" if max(s["before_ns"], s["after_ns"]) <= 1.15 * best else "not judged"
    return dict(calibration=profile, best_ns=best, samples=samples)


def projection(data):
    samples = data["samples"]
    best = data["best_ns"]
    assert 0 < best <= min(min(s["before_ns"], s["after_ns"]) for s in samples)
    valid = []
    observed = []
    for s in samples:
        assert min(s["before_ns"], s["after_ns"]) > 0
        row = rates(s["output"])
        observed.append(row)
        if max(s["before_ns"], s["after_ns"]) <= 1.15 * best:
            assert s["status"] == "valid"
            valid.append(row)
        else:
            assert s["status"] == "not judged"

    # No rejected run enters a median. With no valid measurements, show
    # aggregate work / elapsed as an explicitly unjudged illustration.
    reducer = statistics.median if valid else statistics.harmonic_mean
    speeds = {k: reducer(r[k] for r in valid or observed) for k in observed[0]}
    state = "valid" if valid else "not judged"
    lines = [
        f'Calibration: **{state}**. {len(valid)} valid, {len(samples)-len(valid)} not judged. '
        f'Best {best/1e6:.6f} ms; cutoff {1.15*best/1e6:.6f} ms.',
        "",
        "| Shape | 1 thread (GMAC/s) | 4 threads (GMAC/s) |",
        "|---|---:|---:|",
    ]
    for name in SHAPES:
        lines.append(f"| {name} | {speeds[name, 1]:.2f} | {speeds[name, 4]:.2f} |")

    lines += ["", "| 3 s of speech | 1 thread (ms) | 4 threads (ms) |", "|---|---:|---:|"]
    costs = []
    for t in (1, 4):
        conv = statistics.mean(1 / speeds[f"48x11/d{d}", t] for d in (1, 3, 5))
        square = 1 / speeds["768x768", t]
        wide = 1 / speeds["768x2048", t]
        costs.append([3150 * (4 * wide + 3 * square) / 7, 900 * square,
                      1800 * conv, 3600 * conv])
    names = ("ALBERT", "Other text, prosody, coarse", "800 Hz generator", "4,800 Hz generator")
    for label, a, b in zip(names, *costs):
        lines.append(f"| {label} | {a:.2f} | {b:.2f} |")
    lines.append(f"| Predicted compute ({state}) | {sum(costs[0]):.2f} | {sum(costs[1]):.2f} |")
    if not valid:
        lines.extend(["", "This is an illustration under load only."])
        peak = max(row[shape, 4] for row in observed for shape in SHAPES)
        lines.append(f"The highest single four-job reading across all shapes was {peak:.2f} GMAC/s; "
                     "it is not a calibrated peak.")
    return "\n".join(lines)


if __name__ == "__main__":
    data = measure(sys.argv[1], 1)
    print(data["samples"][0]["output"], data["samples"][0]["status"])
    expected = projection(SAVED)
    assert expected in Path("docs/KERNELS.md").read_text(), "published rates or projection disagree with raw data"
