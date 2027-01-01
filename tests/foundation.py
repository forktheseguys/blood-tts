# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for tracked source attribution and the command."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile


def origin(work):
    # A nested repo keeps the caller's index intact, also under a Git hook.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["BLOOD_TTS_PRIVATE"] = "private-checkout"
    repo = work / "scan"
    repo.mkdir()
    sp.run(["git", "init", "-q"], cwd=repo, env=env, check=True)
    scanner = Path("checks/origin.sh").resolve()
    cases = [
        ("README.md", "An ordinary description.", 0),
        ("README.md", "private-checkout", 1),
        ("docs/raw.json", '"PRIVATE-CHECKOUT"', 1),
        ("data/english.lex", "private-checkout-lab", 1),
        ("tools/build.sh", f"# {Path.home()}/tmp", 1),
        ("NOTICE", "private-checkout", 1),
        ("docs/private-checkout.md", "", 1),
    ]
    failures = []
    for path, content, expected in cases:
        f = repo / path
        f.parent.mkdir(exist_ok=True)
        f.write_text(content + "\n")
        sp.run(["git", "add", path], cwd=repo, env=env, check=True)
        p = sp.run(["sh", scanner], cwd=repo, env=env, capture_output=True, text=True)
        if p.returncode != expected or (expected and path not in p.stderr):
            failures.append((path, content, expected, p.returncode, p.stderr))
        f.write_text("")
        sp.run(["git", "add", path], cwd=repo, env=env, check=True)
    assert not failures, failures
    print("Origin: tracked file contents and paths checked")


def cli(binary, model, work):
    def run(*args, folder=model, status=0):
        p = sp.run([binary, *args], env=dict(os.environ, BLOOD_TTS_MODEL=str(folder)),
                   text=True, capture_output=True)
        assert p.returncode == status, (args, p)
        assert (bool(p.stderr) and not p.stdout) if status else not p.stderr, p
        return p.stdout

    voices = json.loads((model / "config.json").read_text())["voices"]["en"]
    assert len(voices) == 10 and voices[0]["name"] == "Eleanor"
    expected = [v["name"] + "\t" + v["description"] for v in voices]
    assert run("--version", folder="/absent").strip().startswith("blood-tts 0.")
    assert run("--voices", "--model", model, folder="/absent").splitlines() == expected
    assert run("--voices").splitlines() == expected
    run("--model", "/absent", "--voices", status=1)
    run("--voices", "--model", status=2)
    default = Path(work) / "models"
    default.mkdir()
    (default / "kitten").symlink_to(model.resolve())
    env = os.environ.copy()
    env.pop("BLOOD_TTS_MODEL", None)
    p = sp.run([Path(binary).resolve(), "--voices"], cwd=work, env=env,
               capture_output=True, text=True, check=True)
    assert p.stdout.splitlines() == expected and not p.stderr
    # A complete voices section is not proof that the file is intact.
    config = (model / "config.json").read_bytes()
    with tempfile.TemporaryDirectory(dir=work) as folder:
        for broken in (config.rstrip()[:-1], config + b"bad", b"{}", b"[]"):
            Path(folder, "config.json").write_bytes(broken)
            run("--voices", folder=folder, status=1)
    print("Command: version, all English voices, model precedence and errors checked")


if __name__ == "__main__":
    if sys.argv[1] == "origin":
        origin(Path(sys.argv[2]))
    else:
        cli(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
