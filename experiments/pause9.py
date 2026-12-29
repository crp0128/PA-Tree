from pathlib import Path
import os,sys,subprocess,signal,time,json,re
here=Path(__file__).resolve().parent
if len(sys.argv)==1:
 assert Path('/proc/8615/cwd').resolve()==here and Path('/proc/8615/cmdline').read_bytes().split(b'\0')[2]==b'nineflow.py'
 os.kill(8615,signal.SIGTERM);os.kill(8615,signal.SIGCONT)
 exec(open('manage.py').read().split('if len(sys.argv)')[0].replace("here/'manage.py'","here/'pause9.py'"))
 sys.argv+=['pause','nineplain']
 with cf.ThreadPoolExecutor(4) as pool:list(pool.map(command,range(4)))
 sys.exit()
i=int(sys.argv[3]);assert int(os.environ['VC_TASK_INDEX'])==i and os.environ['MA_JOB_NAME']==here.parent.name
d=here/'nineplain'/str(i)
pid=[63091,144748,143835,144034][i]
assert os.getpgid(pid)==pid and Path('/proc/%d/cwd'%pid).resolve()==d
assert str(d/'worker.py').encode() in Path('/proc/%d/cmdline'%pid).read_bytes().split(b'\0')
os.killpg(pid,signal.SIGTERM)
time.sleep(8)
free=re.findall('No running processes found in NPU ([0-9]+)',subprocess.check_output(['npu-smi','info'],text=True))
print('free',free)
left={s:{l:[j for j in ids if not (d/'results'/s/f'{j:04}.json').exists()]for l,ids in nodes[str(i)].items()}for s,nodes in json.load(open(d/'assignment.json')).items()}
(here/f'remaining-{i}.json').write_text(json.dumps(left))
print('saved',len(list(d.glob('results/*/*.json'))))
