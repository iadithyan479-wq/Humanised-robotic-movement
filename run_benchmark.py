"""Run the full ORCS Humanoid Dodge Lab benchmark and enforce the >=90% accuracy gate."""

import sys

from orcs_project.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
