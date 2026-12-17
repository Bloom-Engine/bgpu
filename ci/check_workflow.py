#!/usr/bin/env python3
"""bgpu's workflow, held to its rules (they were Bloom-Engine/engine's tools/check-ci-contract.js
until bgpu got its own repository): every step runs in bash, none is advisory, each of the four
devices is one `ci/kit.sh <target>` job whose logs are uploaded, Windows' lavapipe and the Vulkan
SDK are pinned by version and checksum, and the kit says when it proved nothing and what Metal
device it found; the macOS row of the tests lints and checks Apple's other systems, with the lock and
with the newest dependencies, and no job but the Metal kit runs on macOS alone; and a closed pull
request's run is cancelled (pr-closed.yml joins its group).

    python3 ci/check_workflow.py      exit 0 when every rule holds, 1 with a FAIL line per rule broken
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["lavapipe-linux", "lavapipe-windows", "warp", "metal"]
PINS = ["MESA_VERSION", "MESA_SHA256", "VULKAN_SDK_VERSION", "VULKAN_SDK_SHA256"]
KIT_SAYS = ["KIT PROVED NOTHING", "MTLCreateSystemDefaultDevice", "no Metal device on a macOS CI runner"]


# The run of a pull request and the run that cancels it at the close: one concurrency group.
GROUP = "  group: bgpu-${{ github.ref }}"
CLOSED = [
    "    types: [closed]\n",
    "  group: bgpu-refs/pull/${{ github.event.pull_request.number }}/merge\n  cancel-in-progress: true\n",
]


# macOS runners are the bottleneck (Bloom-Engine/engine issue 593): two macOS jobs a run, the
# tests' macOS row, which also lints and checks iOS, tvOS and visionOS, and the Metal kit.
LINT = [
    "        if: ${{ matrix.os == 'macos-15' }}\n        run: cargo fmt --check\n",
    "        if: ${{ !cancelled() && matrix.os == 'macos-15' }}\n        run: |\n          cargo clippy --release --locked --no-deps -- \\\n",
    "        if: ${{ !cancelled() }}\n        run: cargo test --release --locked\n",
    "        if: ${{ !cancelled() && matrix.os == 'macos-15' }}\n        run: |\n          cargo check --release --locked --lib --target aarch64-apple-ios \\\n            --target aarch64-apple-tvos --target aarch64-apple-visionos\n",
    "        if: ${{ !cancelled() && matrix.os == 'macos-15' }}\n        run: |\n          cargo update\n          cargo check --release --lib --target aarch64-apple-darwin --target aarch64-apple-ios \\\n            --target aarch64-apple-tvos --target aarch64-apple-visionos\n",
]


def problems(workflow, kit, closed):
    found = []
    on_mac = re.findall(r"^  ([a-z0-9-]+):\n(?:    .*\n|\n)*?    runs-on: macos-", workflow, re.M)
    if on_mac != ["metal"]:
        found.append(f"bgpu.yml: metal must be the only job on macOS alone, found: {' '.join(on_mac) or 'none'}")
    for text in LINT:
        if text not in workflow:
            found.append(f"bgpu.yml: the tests job must keep: {' '.join(text.split())}")
    if GROUP not in workflow:
        found.append(f"bgpu.yml must keep the group pr-closed.yml cancels: {GROUP.strip()}")
    for text in CLOSED:
        if text not in closed:
            found.append(f"pr-closed.yml must keep: {' '.join(text.split())}")
    if not re.search(r"^defaults:\n  run:\n    shell: bash\n", workflow, re.M):
        found.append("bgpu.yml must default every step to bash (defaults: run: shell: bash)")
    if re.search(r"continue-on-error\s*:\s*true", workflow):
        found.append("bgpu.yml contains an advisory step")
    for target in TARGETS:
        if not re.search(rf"^  {re.escape(target)}:$", workflow, re.M):
            found.append(f"bgpu.yml has no {target} job")
        if f"        run: ci/kit.sh {target}\n" not in workflow:
            found.append(f"bgpu.yml does not run: ci/kit.sh {target}")
        if f"            target/kit/{target}\n" not in workflow:
            found.append(f"bgpu.yml does not upload target/kit/{target}")
    for pin in PINS:
        value = re.search(rf"^ +{pin}: *(\S.*)$", workflow, re.M)
        if not value or not value.group(1).strip().strip("\"'"):
            found.append(f"bgpu.yml does not pin {pin}")
    for text in KIT_SAYS:
        if text not in kit:
            found.append(f"ci/kit.sh omits: {text}")
    return found


def main():
    workflow = (ROOT / ".github/workflows/bgpu.yml").read_text(encoding="utf-8")
    kit = (ROOT / "ci/kit.sh").read_text(encoding="utf-8")
    closed = (ROOT / ".github/workflows/pr-closed.yml").read_text(encoding="utf-8")
    if "--self-test" in sys.argv[1:]:
        # The rules must see a broken workflow: one job's kit call taken out, one step made advisory.
        broken = workflow.replace("        run: ci/kit.sh warp\n", "        run: true\n") + "\n# continue-on-error: true\n"
        broken = broken.replace("        run: cargo fmt --check\n", "        run: true\n")
        broken = broken.replace("          cargo update\n", "")
        found = problems(broken, kit, closed.replace("cancel-in-progress: true", "cancel-in-progress: false"))
        wanted = [
            "bgpu.yml does not run: ci/kit.sh warp",
            "bgpu.yml contains an advisory step",
            "pr-closed.yml must keep: " + " ".join(CLOSED[1].split()),
            "bgpu.yml: the tests job must keep: " + " ".join(LINT[0].split()),
            "bgpu.yml: the tests job must keep: " + " ".join(LINT[4].split()),
        ]
        missed = [w for w in wanted if w not in found]
        for m in missed:
            print(f"FAIL  self-test: not reported: {m}")
        print(f"check_workflow self-test: {len(wanted) - len(missed)} of {len(wanted)} reported")
        return 1 if missed else 0
    found = problems(workflow, kit, closed)
    for line in found:
        print(f"FAIL  {line}")
    print(f"check_workflow: {len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
