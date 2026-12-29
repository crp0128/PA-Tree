"""Isolate the long request so other rows keep the 8192 graph path."""
import sys,os,subprocess,json
from pathlib import Path
script,root,side,lane,assignment,mode=sys.argv[1:]
ids=json.loads(Path(assignment).read_bytes())[side][os.environ['VC_TASK_INDEX']][lane]
args=[sys.executable,'-u',script,root,side,lane,assignment,mode]
if 2682 in ids:
 print('LONG_START',side,flush=True)
 status=subprocess.run(args,env=dict(os.environ,ENGRAM_EVAL_CONTEXT='11264',NINE_LENGTH_MODE='long')).returncode
 print('LONG_END',side,status,flush=True)
 if status:sys.exit(status)
os.environ.update(ENGRAM_EVAL_CONTEXT='8192',NINE_LENGTH_MODE='short')
os.execv(sys.executable,args)
