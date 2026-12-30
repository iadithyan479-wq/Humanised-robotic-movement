"""Open either the live interactive MuJoCo/Viser viewer or the offline 3D Replay Dashboard."""

import sys

from orcs_project.cli import main

if __name__ == "__main__":
    args = sys.argv[1:] or ["dashboard"]
    raise SystemExit(main(args))
