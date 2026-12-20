"""Run, resume or verify a fixed development batch. No Test entry point."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from sim.g3_raw import require
from sim.g7_inputs import schedule,verify
from sim.g7_session import run
from sim.g7_eval import publish
from sim.g7_store import Journal,owner,canonical


def recovery(root,python):
    # Kill only our own TEST_ONLY child after confirmed physical steps.
    cmd=[sys.executable,"-B","-u","-m","tools.check_g7","run","--out",str(root),
         "--python-ml",str(python),"--test-only"]
    require(not root.exists(),"nonempty recovery target")
    child=subprocess.Popen(cmd)
    print("child",child.pid,cmd,flush=True)
    while child.poll() is None:
        if (root/"events.db").exists() and (root/"events.db").stat().st_size>65536:
            j=Journal(root,readonly=True)
            try:
                row=j.db.execute("SELECT raw FROM events WHERE json_extract(raw,'$.kind')='physics' ORDER BY id DESC LIMIT 1").fetchone()
            finally:
                j.close()
            if row and json.loads(row[0])["value"]["step"]>=2500:
                child.kill()
                break
        time.sleep(.05)
    rc=child.wait()
    print("child killed",rc,flush=True)
    require(rc!=0,"child completed before interruption")
    time.sleep(12)
    for i in range(2):
        subprocess.run(cmd+["--resume"],check=True)
    result=publish(root)
    require([x["summary"]["status"] for x in result["attempts"]][:1]==["INTERRUPTED"]
            and result["totals"]["attempts"]==2 and result["closed"],"recovery")
    print("recovered",result["totals"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["preflight","run","metrics","recovery"])
    p.add_argument("--out","--run",type=Path,required=True)
    p.add_argument("--python-ml",type=Path)
    p.add_argument("--test-only",action="store_true")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    root=a.out
    print(sys.version,sys.argv,Path.cwd(),shutil.disk_usage(Path.cwd()),time.time(),flush=True)
    if a.command=="preflight":
        print(verify(),schedule())
        subprocess.run([str(a.python_ml),"-B","-m","sim.g7_act","offline"],check=True)
    elif a.command=="run":
        if not a.test_only:
            verify()
        run(root,a.python_ml,a.resume,a.test_only)
    elif a.command=="metrics":
        result=publish(root)
        print(canonical({k:v for k,v in result.items() if k!="attempts"}))
    else:
        recovery(root,a.python_ml)


if __name__=="__main__":
    main()
