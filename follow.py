from pathlib import Path
import time,json,sys,subprocess
here=Path(__file__).resolve().parent
waiting=set(range(4))
while waiting:
 for i in sorted(waiting):
  d=here/'online'/str(i)
  exits=list(d.glob('adapter-node*.exit'))
  if not exits or not exits[0].stat().st_size:continue
  if json.loads(exits[0].read_text()) or len(list(d.glob('results/*/*.json')))!=128:
   print('CHECK',i,flush=True);waiting.remove(i);continue
  if not (here/'seeds'/str(i)/'worker.log').exists():
   time.sleep(8)
   subprocess.run([sys.executable,'-c','__file__="manage.py";exec(open("manage.py").read().split("if len(sys.argv)")[0]);sys.argv=["manage.py","start","seeds"];command('+str(i)+')'],check=True)
  waiting.remove(i)
 time.sleep(45)

