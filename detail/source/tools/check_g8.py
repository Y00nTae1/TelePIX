import argparse
from pathlib import Path
from sim.g8_validation import preflight,run


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("preflight","run","analyze","protocol","replay"))
    p.add_argument("--out","--run",type=Path,required=True)
    p.add_argument("--python-ml",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--case")
    args=p.parse_args()
    if args.mode=="preflight":
        preflight(args.out)
    elif args.mode=="run":
        run(args.out,args.python_ml,args.resume)
    else:
        from sim.g8_metrics import analyze,protocol,replay
        if args.mode=="replay":
            replay(args.out,args.case)
        else:
            dict(analyze=analyze,protocol=protocol)[args.mode](args.out)


if __name__=="__main__":
    main()
