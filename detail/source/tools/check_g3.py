"""Build and validate actual G3 expert datasets."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cuda = commands.add_parser("cuda")
    cuda.add_argument("--device", required=True, choices=["cuda"])
    cuda.add_argument("--out", type=Path, required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--out", type=Path, required=True)
    collect = commands.add_parser("collect")
    collect.add_argument("--root", type=Path, required=True)
    collect.add_argument("--block", required=True,
                         choices=["pilot-first", "pilot-paired", "initial50", "main-rest150", "val50"])
    collect.add_argument("--physics-root", type=Path)
    collect.add_argument("--source-repo", type=Path, help=argparse.SUPPRESS)
    collect.add_argument("--resume", action="store_true")
    collect.add_argument("--reproduce-pilot", action="store_true",
                         help="Replay planned Pilot placements in a fresh isolated output")
    collect.add_argument("--pilot-index", type=int, action="append", default=[],
                         help="Select an allocated Pilot index for isolated reproduction")
    export = commands.add_parser("export")
    export.add_argument("--root", type=Path, required=True)
    export.add_argument("--block", required=True, choices=["pilot", "development"])
    export.add_argument("--out", type=Path)
    audit = commands.add_parser("audit")
    audit.add_argument("--root", type=Path, required=True)
    audit.add_argument("--block", required=True, choices=["pilot", "development"])
    audit.add_argument("--out", type=Path)
    audit.add_argument("--cuda", action="store_true")
    recovery = commands.add_parser("recovery")
    recovery.add_argument("--root", type=Path, required=True)
    recovery.add_argument("--physics-root", type=Path)
    recovery.add_argument("--ml-python", type=Path)
    recovery.add_argument("--recovery-child", help=argparse.SUPPRESS,
                          choices=["during-record", "before-marker", "after-marker",
                                   "physical-fail", "resume", "lock"])
    recovery.add_argument("--export-target", type=Path, help=argparse.SUPPRESS)
    recovery.add_argument("--export-child", choices=["interrupt", "rebuild", "verify"], help=argparse.SUPPRESS)
    profile = commands.add_parser("profile")
    profile.add_argument("--root", type=Path, required=True)
    profile.add_argument("--out", type=Path, required=True)
    profile.add_argument("--earlier", type=Path)
    profile.add_argument("--contacts", action="store_true")
    profile.add_argument("--block", required=True, choices=["pilot", "initial50", "main-rest150",
                                                           "val50", "development", "all-development"])
    args = parser.parse_args()
    if args.command == "cuda":
        from sim.g3_cuda import run

        run(args.device, args.out)
    elif args.command == "plan":
        from sim.g3_split import make_plan

        make_plan(args.config, args.out)
    elif args.command == "collect":
        from sim.g3_record import run_collection

        return run_collection(args.root, args.block, args.resume, args.physics_root, args.source_repo,
                              reproduce=args.reproduce_pilot, indices=args.pilot_index)
    elif args.command == "export":
        from sim.g3_dataset import export

        export(args.root.resolve(), args.block, args.out.resolve() if args.out else None)
    elif args.command == "audit":
        from sim.g3_audit import audit

        audit(args.root.resolve(), args.block, cuda=args.cuda,
              output=args.out.resolve() if args.out else None)
    elif args.command == "recovery":
        from sim.g3_recovery import export_child, fixture_child, run_recovery

        if args.recovery_child:
            fixture_child(args.root.resolve(), args.recovery_child)
        elif args.export_child and args.export_target:
            export_child(args.root.resolve(), args.export_target.resolve(), args.export_child)
        elif args.physics_root and args.ml_python:
            run_recovery(args.root, args.physics_root, args.ml_python)
        else:
            parser.error("recovery requires --physics-root and --ml-python")
    elif args.command == "profile":
        from sim.g3_profile import profile

        print(profile(args.root.resolve(), args.block, args.out.resolve(),
                      args.earlier.resolve() if args.earlier else None, contacts=args.contacts))


if __name__ == "__main__":
    raise SystemExit(main())
