from pathlib import Path
import json,gzip,hashlib,numpy as np,sys
full=len(sys.argv)==1
out={}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.load(gzip.open(p))
for mode in ['on','off']:
 bank=read(f'thinking/{mode}/0/inputs.json.gz')
 out[mode]={}
 for group in (['thinking','cdtest'] if full else ['thinking']):
  for i in range(4):
   d=Path(group)/mode/str(i)
   assert read(d/'inputs.json.gz')==bank
   for f,k in json.load(open(d/'lock.json')).items():assert sha(d/f)==k,(d,f)
   if full:assert not json.load(open(d/f'adapter-node-{i:02}.exit'))
 for side in ('dspine','dflash2'):
  def files(folder):
   a=list(Path(folder).glob('?/results/'+side+'/*.json'))
   x={int(f.stem):f for f in a};assert len(a)==len(x)
   return x
  common=files('thinking/'+mode)
  new=files('cdtest/'+mode)if full else {}
  if full:assert sorted(new)==sorted(common)==list(range(256))
  if not common:continue
  hist=files('seeds') if mode=='on' else None
  native=json.load(open('historic-'+side+'.json')) if mode=='on' else None
  rows=[];methods=['native','noTable','A','B']+(['C','D','matchedOff']if full else [])
  for j,f in sorted(common.items()):
   def checked(p):
    v=json.load(open(p))
    assert v['matched_output'] and v['index']==j and v['performance_cap']==2048
    assert all(v[k]==bank[j][k]for k in ('seed','dataset','id')) and v['prompt_tokens']==len(bank[j]['tokens'])
    return v['arms']
   x=checked(f);q=checked(hist[j]) if hist else x
   def get(a,name):return a['interval-'+name+'-fast-onepass']
   a=[native[str(j)]if native else x['native-draftgraph'],get(q,'NoTable'),get(x,'Parent'),get(x,'Think')]
   if hist:assert a[2]['tree_sha256']==get(q,'Parent')['tree_sha256']
   if full:
    z=checked(new[j]);a.extend([get(z,k)for k in ['NewOn','NewMix','NewOff']])
   assert len({v['output_sha256']for v in a})==1
   for v in a:assert 0<v['generated_tokens']<=2048 and 0<v['proposed_nodes']<=v['rounds']*7 and v['elapsed_s']>0
   for v in a[1:]:assert v['serial_proposals']==0 and v['frontier_graph_rounds']==v['rounds']
   rows.append([[v[k]for k in ('generated_tokens','rounds','proposed_nodes','elapsed_s')]for v in a])
  r=np.array(rows,dtype='f8')
  def stats(r):
   t,v,n,s=r.sum(0).T
   return np.stack([(t-len(r))/v,n/v,t/s,t/len(r)],axis=-1)
  res=dict(n=len(rows),stats=dict(zip(methods,stats(r).tolist())))
  print(mode,side,len(r),np.round(stats(r)[:,0],5),flush=True)
  if len(rows)==256:
   rng=np.random.default_rng(1712)
   sim=np.array([stats(r[rng.integers(256,size=256)])[:,0]for i in range(3000)])
   res['ci']={m+'-'+n:np.quantile(sim[:,methods.index(m)]-sim[:,methods.index(n)],[.025,.975]).tolist()for m,n in [('A','noTable'),('B','A'),('C','A'),('D','A'),('C','B'),('C','matchedOff'),('D','C')] if m in methods}
  out[mode][side]=res
Path('four.json' if full else 'two.json').write_text(json.dumps(out,indent=2))
