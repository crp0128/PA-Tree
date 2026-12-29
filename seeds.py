import gzip,json,sys,subprocess,shutil
from pathlib import Path
subprocess.run(['python','prepare.py','seeds'],check=True)
here=Path(__file__).resolve().parent
teacher=here.parent/'teacher-resume-20261216'
for i in range(4):
 d=here/'seeds'/str(i)
 rows=json.load(gzip.open(d/'inputs.json.gz'))
 seeds=[0,1000003,2000003]
 records=[dict(r,seed=int(r['seed'])+delta)for delta in seeds for r in rows]
 with gzip.open(d/'inputs.json.gz','wt')as f:json.dump(records,f)
 # schedule all three repetitions for a prompt on the same lane
 plan=json.loads((d/'assignment.json').read_text())
 for nodes in plan.values():
  for node,lanes in nodes.items():
   for l,idx in lanes.items():
    lanes[l]=[x+256*s for x in idx for s in range(3)]
 (d/'assignment.json').write_text(json.dumps(plan))
 for f in ['accelerated_graph.py','accelerated_bins.py','lut_event.py']:
  s=(teacher/f).read_text()
  if f!='accelerated_bins.py':
   h,b=s.split('\n',1);s=h+'\nroot=root.parent/"teacher-resume-20261216"\n'+b
  (d/f).write_text(s)
 def edit(f,*pairs):
  p=d/f;s=p.read_text()
  for a,b in pairs:
   assert a in s,a
   s=s.replace(a,b)
  compile(s,f,'exec');p.write_text(s)
 edit('vgraph.py',('from pathsolver import solve,POLICIES',"""from pathsolver import solve,POLICIES
POLICIES['NoTable']=POLICIES['A6']"""),("self.parent=kind in ('p1','p3','share')","self.parent=kind in ('p1','p3','share','noTable')"),("if self.parent:kind='VH'","if self.parent:kind='skipTable' if kind=='noTable' else 'VH'"),("if key not in router.pinned:router.pinned[key]=Position","if kind=='NoTable':key='noTable'\n    if key not in router.pinned:router.pinned[key]=Position"))
 edit('coverage.py',('from vgraph import fast as fast_select',"""from vgraph import fast as pa_select
    from accelerated_graph import fast as qr_select
    def fast_select(*args):
        return (qr_select if args[7] in ('Q','R') else pa_select)(*args)"""),("['native-draftgraph', 'interval-A6-fast-onepass']",repr(['interval-'+x+'-fast-onepass' for x in ['Q','R','NoTable','A6']])),('offset=index%len(methods)','offset=(index//256+index%8+index%256//8)%len(methods)'))
 print(i,len(records))

