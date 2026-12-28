#!/usr/bin/env python3
"""Check Cargo's production desktop features and inputs."""

import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# These files supply test inputs or dispatch replay events inside a test window.
TEST_INPUTS = ("assets/samples.json", "assets/sessions.json", "src/mock.rs",
               "src/replay.rs", "src/replay/saved_states.rs", "src/simulation.rs", "src/window_checks.rs")
PRODUCTION = ("src/main.rs", "src/saved.rs", "src/saved/store.rs", "src/reader.rs")


def validate_inputs(dependencies, features):
    """Inspect the actual Cargo compilation, including cached artifacts."""
    for crate, forbidden in (("eremite_app", {"snapshots"}), ("gpui", {"test-support"}),
                             ("gpui_platform", {"test-support"}), ("eremite_gpui", {"snapshots"}),
                             ("eremite_core", {"engine"})):
        if crate not in features or features[crate] & forbidden:
            raise ValueError(f"Missing production crate or unexpected features for {crate}")
    for name in PRODUCTION + TEST_INPUTS:
        if (name in PRODUCTION) != (ROOT / "app" / name in dependencies):
            raise ValueError(f"Unexpected desktop build input set for {name}")


def production(cargo):
    """Use the normal target in this checkout, regardless of prior replay builds."""
    build = subprocess.run(
        [cargo, "build", "--locked", "--release", "-p", "eremite-app", "--bin",
         "eremite-app", "--message-format=json-render-diagnostics"],
        cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE)
    features = {}
    binary = None
    for line in build.stdout.splitlines():
        msg = json.loads(line)
        if msg["reason"] != "compiler-artifact":
            continue
        target = msg["target"]
        features.setdefault(target["name"], set()).update(msg["features"])
        if target["name"] == "eremite-app" and target["kind"] == ["bin"]:
            if (Path(target["src_path"]) != ROOT / "app/src/main.rs" or
                    msg["profile"]["test"] or msg["features"]):
                raise ValueError("Expected the regular desktop entry point without test features")
            binary = Path(msg["executable"])
    if not binary or not binary.is_file():
        raise ValueError("Cargo did not report the desktop executable")
    # Cargo lists source files and include_str! inputs in make dependency syntax.
    record = binary.with_suffix(".d").read_text().split(": ", 1)[1]
    dependencies = {Path(path.replace("\\ ", " "))
                    for path in re.split(r"(?<!\\) ", record.strip())}
    validate_inputs(dependencies, features)
    # The negative control modifies only the in-memory dependency list.
    try:
        validate_inputs(dependencies | {ROOT / "app/src/simulation.rs"}, features)
    except ValueError:
        return binary
    raise RuntimeError("The production check accepted the simulated backend")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cargo", default="cargo")
    production(parser.parse_args().cargo)
    print("Production target and negative control passed.")
