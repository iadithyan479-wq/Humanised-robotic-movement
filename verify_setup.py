"""Verify ORCS repository integrity, pinned deps, checkpoint SHA-256, and nominal stand clip."""

from orcs_project.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["verify"]))
