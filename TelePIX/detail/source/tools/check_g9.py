"""Explicit development, one-shot evaluation and read-only verification commands."""
import argparse
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("preflight","rehearse","seal","evaluate","analyze","replay","status"))
    p.add_argument("--out",type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--python-ml",type=Path)
    args=p.parse_args()
    if args.command!="evaluate" or args.resume:
        def guard(event,params):
            if event=="open" and isinstance(params[0],(str,bytes)) and Path(os.fsdecode(params[0])).name.lower()=="test-reservation.json":
                raise PermissionError("G9 reservation is closed")
        sys.addaudithook(guard)
    from sim.g9_inputs import preflight,read
    from sim.g7_store import owner,Journal
    from sim.g9_registration import issue,seal
    from sim.g9_session import run
    from sim.g9_report import analyze,receipt
    with owner():
        if args.command=="preflight":
            preflight(args.out)
        elif args.command in ("rehearse","evaluate"):
            root,plan=issue(args.out,args.python_ml,args.command=="rehearse",args.resume)
            run(root/"stream",plan,resume=bool(args.resume))
        elif args.command=="seal":
            seal(args.out,args.run)
        elif args.command=="analyze":
            analyze(args.run)
        elif args.command=="replay":
            proof=receipt(args.run)
            print("REPLAY",len(proof["published"]),args.run/"analysis/selection.json")
        elif args.command=="status":
            j=Journal(args.run/"stream",readonly=True)
            try:
                for row,_,_ in j.records():
                    if row["kind"] in ("begin","commit","interrupted","missing","error","closed"):
                        print(row["id"],row["kind"],row["attempt"],row["value"])
                print("head",j.seq,j.head,"planned",len(read(args.run/"plan.json")["design"]["units"]))
            finally:
                j.close()


if __name__=="__main__":
    main()
