"""Command-line entry points for exporting and running a portable plan."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

from . import check_run, plan, run


def main():
    parser = argparse.ArgumentParser(prog="python -m abiss_tasks")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("plan")
    create.add_argument("params", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("--replay", action="store_true")
    create.add_argument("--build", type=Path)
    create.add_argument("--memory-mib", type=int, default=4096)
    for name in ("run", "verify"):
        command = commands.add_parser(name)
        command.add_argument("plan", type=Path)
        command.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        spec = plan(json.loads(args.params.read_text()), replay=args.replay,
                    build=args.build, memory_mib=args.memory_mib)
        with args.output.open("x") as stream:
            json.dump(spec, stream, allow_nan=False)
        print(json.dumps(dict(id=spec['id'], static_units=len(spec['tasks']))))
    else:
        spec = json.loads(args.plan.read_text())
        with contextlib.redirect_stdout(sys.stderr):
            records = (run if args.command == 'run' else check_run)(spec, args.root)
        print(json.dumps(records[spec['tasks'][-1]['id']], sort_keys=True))


if __name__ == '__main__':
    main()
