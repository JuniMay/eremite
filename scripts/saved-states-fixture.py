#!/usr/bin/env python3
"""Exercise the packaged Saved states UI with private, disposable data."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "build" / "eremite.app" / "Contents" / "MacOS" / "eremite-app"
# Little-endian disk records in core/src/saved/index.rs.
HEADER = struct.Struct("<8sII32s32sQQQII")
PART = struct.Struct("<IIQQII")
LEGACY, NAMED, MISMATCH = 2, 3, 4
MEDIA_POSITIONS = 994
CHECKSUM_START = 48
# Alpha can read both sequences. Beta has no token for the word "visible".
WORDS = ("Saved", "Ġtext", "Ġis", ".", "Named", "Legacy", "Ġupdated", "Ġvisible")
ROLES = ("<｜User｜>", "<｜Assistant｜>")


def payload(value):
    """Encode stable, path-independent JSON bytes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def tokenizer(words):
    """Make a byte-alphabet vocabulary with the role IDs after the text IDs."""
    return {
        "model": {"vocab": {word: i for i, word in enumerate(words)}},
        "added_tokens": [
            {"id": i, "content": role} for i, role in enumerate(ROLES, len(WORDS))
        ],
    }


def mapping():
    """Match the ID, token bytes and added-token flags used by the desktop."""
    checksum = hashlib.sha256()
    for i, word in enumerate(WORDS + ROLES):
        raw = word.replace("Ġ", " ").encode()
        checksum.update(struct.pack("<BQ", i >= len(WORDS), len(raw)))
        checksum.update(raw)
    return checksum.digest()


def write_state(states, state_id, *, changed=False):
    """Write a one-branch index. The reader checks row size but never loads tensors."""
    version = LEGACY if state_id == LEGACY else NAMED
    first_word = "Legacy" if version == LEGACY else "Named"
    user = len(WORDS)
    media = tuple(range(-1, -1 - MEDIA_POSITIONS, -1)) if version == LEGACY else ()
    adjective = WORDS.index("Ġupdated" if changed else "Ġvisible")
    tokens = (user, WORDS.index(first_word), 1, 3, *media, user + 1, 0, 1, 2, adjective, 3)
    rows = b"fixture"
    key = mapping() if version == NAMED else bytes([0xA1]) * 32
    index = bytearray(HEADER.pack(b"EREMITEI", version, 0, bytes(32), key,
                                  1, 0, len(tokens), 1, 0))
    index.extend(PART.pack(0, len(tokens), len(rows), state_id, 0, 0))
    index.extend(struct.pack(f"<{len(tokens)}i", *tokens))
    if version == NAMED:
        # State 4 names Beta, whose installed vocabulary has since changed.
        model, tag = ("Alpha", "fixture") if state_id == NAMED else ("Beta", "mismatch")
        index.extend(payload({
            "model": model, "tag": tag, "checkpoint": f"~/models/{model}",
            "context_length": 4096, "experts": None,
            "layout": {"family": "DeepSeek V4.1", "version": 1, "packed": False,
                       "fp8": False, "mtp_rows": False, "ring_rows": 0,
                       "draft_buffers": False},
        }))
    index[16:CHECKSUM_START] = hashlib.sha256(index[CHECKSUM_START:]).digest()
    (states / f"{state_id}-0.rows").write_bytes(rows)
    (states / f"{state_id}.state").write_bytes(index)


def populate(home, port, *, changed=False, absolute=False):
    """Provide normal desktop inputs under a new HOME. No model weights are needed."""
    states = home / "states"
    states.mkdir(mode=0o700)
    (states / "lock").touch(mode=0o600)
    write_state(states, LEGACY, changed=changed)
    write_state(states, NAMED)
    write_state(states, MISMATCH)
    # Both replay drivers refresh the index from the same independent file.
    replacement = home / "replacement"
    replacement.mkdir(mode=0o700)
    write_state(replacement, LEGACY, changed=True)
    root = home if absolute else Path("~")
    models = []
    for name, family, words in (("Alpha", "deepseek_v41", WORDS),
                                ("Beta", "qwen4_moe", WORDS[:-1])):
        path = home / "models" / name
        path.mkdir(parents=True)
        (path / "config.json").write_bytes(payload({"model_type": family}))
        (path / "tokenizer.json").write_bytes(payload(tokenizer(words)))
        # Library discovery checks the manifest and a nonempty file, not its contents.
        (path / "model.safetensors.index.json").write_bytes(
            payload({"weight_map": {"fixture": "stub.safetensors"}}))
        (path / "stub.safetensors").write_bytes(b"fixture")
        models.append({"id": name, "model": str(root / "models" / name)})
    (home / "models.json").write_bytes(payload({"models": models}))
    (home / "clients.json").write_bytes(payload({"codex": {"home": str(root / "client")}}))
    # Exercise cold startup without credentials. The normal client stays offline
    # before polling, independently of how the OS treats an unlistened port.
    (home / "server.json").write_bytes(payload({
        "host": "127.0.0.1", "port": port, "state_dir": str(root / "states"),
        "api_key_file": str(root / "offline-test-key"),
    }))


def launch_args(home, binary=APP):
    """Pass the same arguments a normal desktop launch accepts."""
    return [str(binary), "--config", str(home / "server.json"),
            "--models", str(home / "models"), "--log", str(home / "server.log")]


def environment(home):
    """Keep the test instance away from real accounts, credentials and proxy settings."""
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "USER", "LOGNAME")
           if k in os.environ}
    env.update(HOME=str(home), TMPDIR=str(home))
    return env


def contents(home):
    """Compare files by relative path so different checkout locations are covered."""
    return {p.relative_to(home): p.read_bytes() for p in home.rglob("*") if p.is_file()}


@contextmanager
def fixture(changed=False):
    """Reserve an unused local address and clean up the private home after exit."""
    base = ROOT / "build" / "wired-states"
    if base.is_symlink():
        raise RuntimeError("The fixture parent cannot be a symlink.")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with socket.socket() as reserved, tempfile.TemporaryDirectory(
        dir=base, prefix="picker-"
    ) as directory:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        home = Path(directory)
        populate(home, port, changed=changed)
        yield home, port


def main():
    """Check the files in two locations or open the real GUI until it quits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=APP, help="desktop executable")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true",
                        help="supply private files to the self-closing GPUI window-checks target")
    parser.add_argument("--timeout", type=int, default=45, help="replay timeout in seconds")
    mode.add_argument("--check", action="store_true",
                        help="compare two generations and check the app inventory without a window")
    mode.add_argument("--write", type=Path, help="create a new private fixture for the GUI tests")
    parser.add_argument("--changed", action="store_true", help="change the saved reply on disk")
    args = parser.parse_args()
    if args.replay and (args.binary.name != "window-checks" or args.changed or args.timeout <= 0):
        parser.error("--replay requires the window-checks executable and a positive timeout")
    if args.write:
        args.write.mkdir(mode=0o700)
        populate(args.write.resolve(), 8000, changed=args.changed, absolute=True)
        return 0
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error("Build the desktop or pass --binary PATH.")
    with fixture(args.changed) as (home, port):
        if args.replay:
            try:
                result = subprocess.run(
                    launch_args(home, binary) + ["--saved-states-check"],
                    cwd=home, env=environment(home), timeout=args.timeout,
                    stdout=subprocess.PIPE, text=True,
                )
            except subprocess.TimeoutExpired:
                raise SystemExit(f"Native replay timed out after {args.timeout} seconds") from None
            print(result.stdout, end="")
            # A native application can exit successfully when the last window
            # closes early. Require the runner to reach its final assertion.
            if (result.returncode or
                    "Native Saved states replay passed" not in result.stdout.splitlines()):
                raise SystemExit("The native replay did not reach its final assertion.")
            return 0
        if args.check:
            with tempfile.TemporaryDirectory(dir=home.parent, prefix="second copy ") as other:
                second = Path(other)
                populate(second, port, changed=args.changed)
                if contents(home) != contents(second):
                    raise RuntimeError("The fixture differs between directories.")
                for folder in (home, second):
                    output = subprocess.check_output(
                        launch_args(folder, binary) + ["--inventory"], cwd=folder,
                        env=environment(folder), text=True, timeout=30)
                    detected = {line.split()[0] for line in output.splitlines()
                                if line.endswith(" true")}
                    if not {"Alpha", "Beta"} <= detected:
                        raise RuntimeError("Both fixture checkpoints must appear in the Library.")
            print("Both copies matched and the desktop found Alpha and Beta.")
            return 0
        with subprocess.Popen(
            launch_args(home, binary), cwd=home, env=environment(home), start_new_session=True
        ) as app:
            print(f"Fixture PID {app.pid}", flush=True)
            print(f"Settings file {home / 'server.json'}", flush=True)
            print("Match the settings file on Startup before opening Saved states.", flush=True)
            try:
                return app.wait()
            except KeyboardInterrupt:
                app.terminate()
                app.wait()
                return 130


if __name__ == "__main__":
    raise SystemExit(main())
