import csv, json, math, os, sqlite3, urllib.request, datetime, threading, time, base64, urllib.error
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import random
TURBO_WORKERS=8
TURBO_RAM=2*1024**3
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DB=ROOT/'deriv_memory.sqlite3'
LOCK=threading.Lock()
STATE={'status':'Загрузка','progress':0}
def open_db():
    db=sqlite3.connect(DB,timeout=60)
    db.execute('PRAGMA busy_timeout=60000')
    db.execute('PRAGMA synchronous=NORMAL')
    return db

def init_db():
    db=sqlite3.connect(DB,timeout=60)
    try:
        db.execute('PRAGMA busy_timeout=60000')
        mode=db.execute('PRAGMA journal_mode=WAL').fetchone()[0]
        if mode.lower()!='wal': raise RuntimeError('SQLite WAL unavailable: '+mode)
    finally: db.close()

def sigmoid(z): return 1/(1+math.exp(-max(-20,min(20,z))))
def features(c,i):
    a=max(sum(abs(c[j]-c[j-1]) for j in range(i-13,i+1))/14,1e-8)
    return [1.0]+[max(-4,min(4,(c[i]-c[i-k])/(a*math.sqrt(k)))) for k in (1,3,5,10,14)]
def predict(w,x): return sigmoid(sum(a*b for a,b in zip(w,x)))
def download(db,live=False):
    import websocket
    url='wss://api.derivws.com/trading/v1/options/ws/public'
    with LOCK: STATE.update(status='Подключение к публичному API Deriv')
    if not live and db.execute('SELECT count(*) FROM candles').fetchone()[0]>=100000: return
    ws=websocket.create_connection(url,timeout=30)
    def request(payload):
        ws.send(json.dumps(payload))
        while True:
            data=json.loads(ws.recv())
            if 'error' in data: raise RuntimeError(str(data['error']))
            if 'errors' in data: raise RuntimeError(str(data['errors']))
            if data.get('msg_type')=='candles': return data['candles']
    try:
        existing=db.execute('SELECT count(*),max(t) FROM candles').fetchone()
        end=int(time.time())//60*60-1
        pages=1 if live else 100
        if not live and existing[0]>=100000: return
        if not live and existing[0]>0:
            oldest=db.execute('SELECT min(t) FROM candles').fetchone()[0]
            end=oldest-1
        for page in range(pages):
            candles=request(dict(ticks_history='frxEURUSD',style='candles',granularity=60,count=120 if live else 5000,start=str(max(0,end-(120 if live else 5000)*60)),end=str(end)))
            rows=[(int(v['epoch']),float(v['close'])) for v in candles if int(v['epoch'])+60<=time.time()]
            rows=[(t,c) for t,c in rows if t<=end]
            before=db.total_changes
            if rows: ingest(db,rows)
            db.executemany('INSERT OR REPLACE INTO ohlc VALUES (?,?,?,?,?)',[(int(v['epoch']),float(v['open']),float(v['high']),float(v['low']),float(v['close'])) for v in candles if all(k in v for k in ('open','high','low','close')) and int(v['epoch'])<=end and int(v['epoch'])+60<=time.time()])
            db.commit()
            added=db.total_changes-before
            with LOCK: STATE.update(history_added=added,history_page=page+1,history_end=end,history_returned=len(candles),feed_closed_age=round(time.time()-max(t for t,c in rows)-60) if rows and live else STATE.get('feed_closed_age'))
            end=min(t for t,c in rows)-1 if rows else end-5000*60
            if live: break
            with LOCK: STATE.update(status='Загрузка Deriv',progress=min(100,int(100*db.execute('SELECT count(*) FROM candles').fetchone()[0]/100000)),candles=db.execute('SELECT count(*) FROM candles').fetchone()[0])
            if db.execute('SELECT count(*) FROM candles').fetchone()[0]>=100000: break
    finally: ws.close()
def ingest(db,rows):
    db.executemany('INSERT OR IGNORE INTO candles VALUES (?,?)',rows);db.commit()
def train(db,publish=True):
    rows=db.execute('SELECT t,c FROM candles ORDER BY t').fetchall()
    ts=[r[0] for r in rows]; c=[r[1] for r in rows]
    if len(c)<200: raise ValueError('Нужно минимум 200 свечей')
    n=len(c); split=int(n*.6); test=int(n*.8)
    rates=[.003,.01,.025,.05,.08]
    weights=[[0.0]*6 for _ in rates]
    examples=[]
    for i in range(14,n-3):
        if ts[i]-ts[i-14]==840 and ts[i+3]-ts[i]==180:
            examples.append((i,features(c,i),c[i+3]-c[i]))
    learned=0
    for i,x,d in examples:
        if i+3>=split: break
        if d==0: continue
        y=float(d>0)
        for k,lr in enumerate(rates):
            w=weights[k]; p=predict(w,x)
            weights[k]=[max(-3,min(3,v+lr*((y-p)*a-.002*v))) for v,a in zip(w,x)]
        learned+=1
        if learned%500==0:
            with LOCK: STATE.update(status='Обучение пяти моделей',progress=int(70*i/split))
    def evaluate(w,lo,hi,threshold):
        wins=losses=draws=0; last=-1
        for i,x,d in examples:
            if i<lo or i+3>=hi or i<last: continue
            p=predict(w,x)
            if abs(p-.5)<threshold-.5: continue
            o=d*(1 if p>.5 else -1)
            wins+=o>0;losses+=o<0;draws+=o==0;last=i+3
        return dict(wins=wins,losses=losses,draws=draws,net=round(.8*wins-losses,2))
    candidates=[]
    for k,w in enumerate(weights):
        for threshold in (.52,.53,.55,.58,.60):
            v=evaluate(w,split,test,threshold)
            candidates.append((v['net'] if v['wins']+v['losses']>=30 else -1e9,k,threshold,v))
    _,k,threshold,val=max(candidates,key=lambda a:a[0])
    w=weights[k]; result=evaluate(w,test,n,threshold)
    model=dict(result,weights=w,learned=learned,candles=n,threshold=threshold,validation=val,model=k+1,models=5,split_time=ts[test],flat_candles=sum(c[i]==c[i-1] for i in range(1,n)),test_start=ts[test])
    if publish:
        (ROOT/'deriv_model.json').write_text(json.dumps(model))
        export(w,threshold)
    with LOCK: STATE.update(model,status='Готово: независимый исторический тест',progress=100,score=round(predict(w,features(c,n-1))*100,2))
    return model
def export(w,threshold):
    terms=' + '.join(f'({int(round(v*100000000))}/100000000)*x{k}' for k,v in enumerate(w))
    lines=['//@version=6','indicator("SNIPER AI MOBILE | EXPORT",overlay=true)','a=math.max(ta.sma(math.abs(close-close[1]),14),0.00000001)','x0=1.0']
    for n,k in enumerate((1,3,5,10,14),1): lines.append(f'x{n}=math.max(-4,math.min(4,(close-close[{k}])/(a*math.sqrt({k}))))')
    lines+=['z='+terms,'p=1/(1+math.exp(-math.max(-20,math.min(20,z))))','var int untilBar=0','ok=timeframe.isminutes and timeframe.multiplier==1 and time-time[14]==840000 and barstate.isconfirmed and bar_index>=untilBar',f'up=ok and p>={int(round(threshold*100))}/100',f'dn=ok and p<={int(round((1-threshold)*100))}/100','untilBar := (up or dn) ? bar_index+3 : untilBar','plotshape(up,style=shape.triangleup,location=location.belowbar,color=color.lime,size=size.tiny)','plotshape(dn,style=shape.triangledown,location=location.abovebar,color=color.red,size=size.tiny)']
    (ROOT/'SNIPER_AI_EXPORT.pine').write_text('\n'.join(lines)+'\n')
def turbo_vector(c,i):
    d=[c[j]-c[j-1] for j in range(i-59,i+1)]
    scale=max(sum(map(abs,d))/60,1e-8)
    f=[]
    for k in (1,2,3,5,8,13,21,34,45,60):
        seg=d[-k:]
        f.extend([sum(seg)/(scale*math.sqrt(k)),sum(seg)/max(sum(map(abs,seg)),1e-8),sum(map(abs,seg))/(k*scale)-1])
    for k in (1,2,3,5,8,13,21,34,45,60):
        seg=d[-k:]; path=[0.]
        for v in seg: path.append(path[-1]+v)
        f.extend([(path[-1]-min(path))/ (scale*math.sqrt(k)),(max(path)-path[-1])/(scale*math.sqrt(k)),sum(v>0 for v in seg)/k-.5])
    return [1.]+[max(-4,min(4,v)) for v in f]
def turbo_chunk(args):
    c,lo,hi=args
    return [turbo_vector(c,i) for i in range(lo,hi)]

def research(db):
    rows=db.execute('SELECT t,c FROM candles ORDER BY t').fetchall()
    ts=[r[0] for r in rows]; c=[r[1] for r in rows]; n=len(c)
    if n<300: return
    test=int(n*.7); hold=int(n*.85)
    configs=[('Линейная',0,.003),('Нейро 8',8,.003),('Нейро 16',16,.003),('Нейро 8 FAST',8,.015),('Нейро 16 FAST',16,.015)]
    models=[]
    for name,h,lr in configs:
        models.append(dict(name=name,h=h,lr=lr,w=[[.07*math.sin(1+j*61+k) for k in range(61)] for j in range(h)],o=[.07*math.cos(j+1) for j in range(h+1)] if h else [0.]*61))
    try:
        import numpy as np
    except ImportError:
        np=None
    if np is not None:
        for m in models:
            m['w']=np.asarray(m['w'],dtype=float).reshape(m['h'],61)
            m['o']=np.asarray(m['o'],dtype=float)
    with LOCK: STATE.update(backend='NumPy' if np is not None else 'Python')
    def forward(m,x):
        if np is not None:
            h=np.tanh(m['w']@x)
            return h,sigmoid(float(m['o']@(np.concatenate(([1.],h)) if m['h'] else x)))
        h=[math.tanh(sum(a*b for a,b in zip(w,x))) for w in m['w']]
        return h,predict(m['o'],[1.]+h if m['h'] else x)
    def learn(m,x,y):
        h,p=forward(m,x); e=y-p; lr=m['lr']; old=m['o'][:]
        if np is not None:
            v=np.concatenate(([1.],h)) if m['h'] else x
            if m['h']:
                m['w']=np.clip(m['w']+lr*(np.outer(e*old[1:]*(1-h*h),x)-.001*m['w']),-3,3)
            m['o']=np.clip(old+lr*(e*v-.001*old),-3,3)
            return
        for j in range(m['h']):
            for k in range(61):
                v=m['w'][j][k];m['w'][j][k]=max(-3,min(3,v+lr*(e*old[j+1]*(1-h[j]**2)*x[k]-.001*v)))
        for k,v in enumerate([1.]+h if m['h'] else x):
            m['o'][k]=max(-3,min(3,old[k]+lr*(e*v-.001*old[k])))
    names=[m['name'] for m in models]+['Ансамбль','Адаптивный']
    errors=[.25]*len(models)
    thresholds=(.51,.52,.53,.54,.55,.56,.58,.60)
    selected=None
    final=dict(w=0,l=0,d=0,last=-1,blocks=[0.]*4)
    stats={(name,threshold):dict(w=0,l=0,d=0,last=-1,blocks=[0.]*4) for name in names for threshold in thresholds}
    pending=[]
    started=time.monotonic()
    # Bounded batches: eight independent feature workers; chronological SGD stays serial.
    pool=ProcessPoolExecutor(max_workers=TURBO_WORKERS,mp_context=mp.get_context('spawn'))
    cache=[]
    cache_start=60
    batch=4096
    with LOCK: STATE.update(turbo_workers=TURBO_WORKERS,turbo_ram_mb=TURBO_RAM//1024**2)
    with LOCK: STATE.update(status='Историческое исследование',progress=0,research_total=n,research_done=0,candles=n)
    for i in range(60,n):
        if i==60 or i>=cache_start+len(cache):
            cache_start=i
            stop=min(n,i+batch)
            step=max(1,(stop-i+TURBO_WORKERS-1)//TURBO_WORKERS)
            jobs=[(c[max(0,j-60):min(stop,j+step)],min(60,j),min(60,j)+min(step,stop-j)) for j in range(i,stop,step)]
            cache=[x for part in pool.map(turbo_chunk,jobs) for x in part]
        if i%250==0:
            elapsed=time.monotonic()-started
            with LOCK: STATE.update(progress=int(100*i/n),research_done=i,research_speed=round(i/max(elapsed,.001)),research_eta=round(elapsed*(n-i)/i))
        if pending and pending[0][0]==i:
            _,j,x,probs=pending.pop(0)
            if ts[i]-ts[j]==180:
                d=c[i]-c[j]
                if test<=j and i<hold:
                    block=min(3,4*(j-test)//max(1,hold-test))
                    for name,p in zip(names,probs):
                        for threshold in thresholds:
                            st=stats[name,threshold]
                            if j<st['last'] or abs(p-.5)<threshold-.5: continue
                            o=d*(1 if p>.5 else -1)
                            st['w']+=o>0;st['l']+=o<0;st['d']+=o==0;st['last']=i
                            st['blocks'][block]+=.8 if o>0 else -1 if o<0 else 0
                if j>=hold and selected is not None:
                    name,threshold=selected
                    p=probs[names.index(name)]
                    if j>=final['last'] and abs(p-.5)>=threshold-.5:
                        o=d*(1 if p>.5 else -1)
                        final['w']+=o>0;final['l']+=o<0;final['d']+=o==0;final['last']=i
                if d!=0:
                    y=float(d>0)
                    errors=[.99*e+.01*(p-y)**2 for e,p in zip(errors,probs)]
                    for m in models: learn(m,x,y)
        if i==hold:
            eligible=[(key,st) for key,st in stats.items() if st['w']+st['l']>=50 and .8*st['w']>st['l'] and sum(v>0 for v in st['blocks'])>=3]
            if eligible: selected=max(eligible,key=lambda item:.8*item[1]['w']-item[1]['l'])[0]
        if ts[i]-ts[i-60]==3600:
            x=cache[i-cache_start];x=np.asarray(x) if np is not None else x;probs=[forward(m,x)[1] for m in models]
            aw=[math.exp(-20*e) for e in errors]
            pending.append((i+3,i,x,probs+[sum(probs)/len(probs),sum(p*w for p,w in zip(probs,aw))/sum(aw)]))
    pool.shutdown(wait=True)
    report=[]
    for (name,threshold),st in stats.items():
        w,l=st['w'],st['l']
        report.append(dict(name=name,threshold=threshold,wins=w,losses=l,draws=st['d'],accuracy=round(100*w/max(1,w+l),2),net=round(.8*w-l,2),positive_blocks=sum(v>0 for v in st['blocks'])))
    if np is not None:
        for m in models:
            m['w']=m['w'].tolist();m['o']=m['o'].tolist()
    (ROOT/'research_v8.json').write_text(json.dumps(dict(report=report,models=models),ensure_ascii=False))
    with LOCK: STATE.update(research=report,selected=selected,holdout=final)
def lab_vector(rows,kind,i):
    c=[r[1] for r in rows]
    return lab_vector_close(rows,c,kind,i)

def lab_vector_close(rows,c,kind,i):
        d=[c[j]-c[j-1] for j in range(i-59,i+1)]
        scale=max(sum(map(abs,d))/60,1e-8)
        x=[1.]
        for k in (3,8,15,30,60):
            q=d[-k:]; move=sum(q); path=sum(map(abs,q))
            x.extend([max(-4,min(4,move/(scale*math.sqrt(k)))),move/max(path,1e-8),sum(v>0 for v in q)/k-.5])
        x.extend([max(-4,min(4,(c[i]-sum(c[i-19:i+1])/20)/(scale*4))),sum(map(abs,d[-5:]))/(5*scale)-1])
        if kind>=12:
            x=[1.]
            for k in (3,5,10,20,40,60):
                q=d[-k:]; a=sum(q)/k; vol=math.sqrt(sum((z-a)**2 for z in q)/k)
                if kind in (12,13): x.extend([a/max(vol,1e-8), (q[-1]-a)/max(vol,1e-8),sum(z*q[j-1] for j,z in enumerate(q) if j)/max(sum(z*z for z in q),1e-16)])
                elif kind in (14,15): x.extend([(c[i]-sum(c[i-k+1:i+1])/k)/max(scale*math.sqrt(k),1e-8),sum(z>0 for z in q)/k-.5, (max(q)+min(q))/scale])
                else: x.extend([sum(q[-max(1,k//2):])/max(sum(map(abs,q)),1e-8),sum(abs(z)>scale*2 for z in q)/k, (q[-1]-q[0])/scale])
            x=[max(-4,min(4,v)) for v in x]
            if kind%2: x.extend([v*abs(v) for v in x[1:]])
            return x
        if kind%2: x.extend([v*abs(v) for v in x[1:]])
        if kind>=4 and kind<8:
            o,h,l=rows[i][2:5]
            span=max(h-l,1e-8) if o is not None else 1.
            x.extend([(c[i]-o)/span,(h-c[i])/span,(c[i]-l)/span,1.] if o is not None else [0.,0.,0.,0.])
        if kind>=8:
            for k in (5,15,30,60):
                q=c[i-k+1:i+1]; span=max(max(q)-min(q),1e-8)
                x.extend([(c[i]-min(q))/span-.5, (c[i]-sum(q)/k)/(scale*math.sqrt(k))])
            x=[max(-4,min(4,v)) for v in x]
        return x
def fast_fold(args):
    cpu_start=time.process_time()
    rows,kind,rate=args
    ts=[r[0] for r in rows]; c=[r[1] for r in rows]
    def vec(i): return lab_vector_close(rows,c,kind,i)
    w=[0.]*len(vec(60)); split=int(len(c)*.6); hold=int(len(c)*.8)
    thresholds=(.53,.55,.57,.60,.63,.66)
    stats={t:[0,0,0,-1] for t in thresholds}; selected=None; final=[0,0,0,-1]
    pending={}
    regime_weights={}
    blocks=[[0,0,0] for _ in range(4)]
    family=kind%3 if kind>=12 else 0
    for i in range(60,len(c)):
        if i==hold:
            eligible=[t for t,v in stats.items() if v[0]+v[1]>=50 and .8*v[0]-v[1]>0]
            selected=max(eligible,key=lambda t:.8*stats[t][0]-stats[t][1]) if eligible else None
        old=pending.pop(i,None)
        if old is not None:
            j,x,p,regime=old
            if ts[i]-ts[j]==180:
                d=c[i]-c[j]
                targets=stats.items() if split<=j and i<hold else [(selected,final)] if j>=hold and selected is not None else []
                for t,v in targets:
                    if j>=v[3] and abs(p-.5)>=t-.5:
                        outcome=d*(1 if p>.5 else -1)
                        v[0]+=outcome>0;v[1]+=outcome<0;v[2]+=outcome==0;v[3]=i
                        if v is final:
                            b=blocks[min(3,4*(j-hold)//max(1,len(c)-hold))]
                            b[0]+=outcome>0;b[1]+=outcome<0;b[2]+=outcome==0
                if d:
                    e=float(d>0)-p
                    current=regime_weights.get(regime,w) if kind%4>=2 else w
                    if family==1:
                        err=(1 if d>0 else -1)-max(-1,min(1,sum(a*b for a,b in zip(current,x))))
                        norm=max(1.,sum(z*z for z in x))
                        updated=[max(-3,min(3,v+rate*(err*z/norm-.003*v))) for v,z in zip(current,x)]
                    elif family==2:
                        y=1 if d>0 else -1
                        err=y if y*sum(a*b for a,b in zip(current,x))<.5 else 0.
                        updated=[max(-3,min(3,v+rate*(err*z-.003*v))) for v,z in zip(current,x)]
                    else: updated=[max(-3,min(3,v+rate*(e*z-.003*v))) for v,z in zip(current,x)]
                    if kind%4>=2: regime_weights[regime]=updated
                    else: w=updated
        if ts[i]-ts[i-60]==3600:
            x=vec(i)
            regime=int(abs(x[5])>.5) if kind%4>=2 else 0
            current=regime_weights.get(regime,w) if kind%4>=2 else w
            pending[i+3]=(i,x,predict(current,x),regime)
    wins,losses,draws,_=final
    return dict(family=family,blocks=[dict(wins=b[0],losses=b[1],draws=b[2],net=round(.8*b[0]-b[1],2)) for b in blocks],weights=w,regimes=regime_weights,trained_until=ts[-1],pid=os.getpid(),cpu_seconds=round(time.process_time()-cpu_start,2),rate=rate,kind=kind,threshold=selected,wins=wins,losses=losses,draws=draws,net=round(.8*wins-losses,2),accepted=selected is not None and wins+losses>=50 and .8*wins-losses>0 and sum(b[0]+b[1]>=10 and .8*b[0]-b[1]>0 for b in blocks)>=3)

def thermal_read():
    sensors=[]
    for p in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try:
            name=(p.parent/'type').read_text().strip()
            if name.lower()=='socd': continue
            raw=float(p.read_text().strip())
            v=raw/1000 if abs(raw)>=1000 else raw
            if not 0<v<120: continue
            n=name.lower()
            kind='battery' if 'batt' in n else 'gpu' if 'gpu' in n else 'cpu' if 'cpu' in n else 'other'
            sensors.append(dict(name=name,zone=p.parent.name,celsius=round(v,1),kind=kind))
        except (OSError,ValueError): pass
    for p in Path('/sys/class/power_supply').glob('*/temp'):
        try:
            if (p.parent/'type').read_text().strip().lower()!='battery': continue
            v=float(p.read_text().strip())/10
            if 0<v<100: sensors.append(dict(name=p.parent.name,zone='power_supply',celsius=round(v,1),kind='battery'))
        except (OSError,ValueError): pass
    limits={'battery':45,'cpu':80,'gpu':80,'other':80}
    hot=[v for v in sensors if v['celsius']>=limits[v['kind']]]
    with LOCK: STATE.update(thermal_sensors=sensors,thermal_hot=hot)
    return max((v['celsius'] for v in sensors),default=None)

def fast_replay(db):
    rows=db.execute('SELECT a.t,a.c,b.o,b.h,b.l FROM candles a LEFT JOIN ohlc b ON a.t=b.t ORDER BY a.t DESC LIMIT 24000').fetchall()[::-1]
    if len(rows)<1000: return []
    workers=min(8,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1))
    coverage=sum(r[2] is not None for r in rows)
    kinds=(0,2,4,6,8,9,10,11) if coverage>=len(rows)*.8 else (0,2,8,9,10,11)
    cycle=int(STATE.get('auto_cycle',1))
    kinds=(2,10,11,12,13,14,15,16,17)
    offset=(cycle%3)*3
    kinds=(kinds[offset:]+kinds[:offset])[:6]
    rng=random.Random(cycle)
    history=summarize_history(ROOT/'evolution_reports.jsonl')
    leaders=history['leaders']
    jobs=[]; seen=set()
    memory=ROOT/'evolution_reports.jsonl'
    if memory.exists():
        for line in memory.open():
            try:
                item=json.loads(line)
                seen.update((v['kind'],v['rate']) for v in item.get('results',[]))
            except (ValueError,KeyError): pass
    for k in kinds:
        parents=[v['rate'] for v in leaders if v['kind']==k]
        while sum(j[1]==k for j in jobs)<4:
            rate=round(max(.00001,min(.05, rng.choice(parents)*10**rng.uniform(-.35,.35) if parents and rng.random()<.7 else 10**rng.uniform(-4,-1.5))),7)
            if (k,rate) in seen: continue
            seen.add((k,rate)); jobs.append((rows,k,rate))
    with LOCK: STATE.update(ohlc_count=coverage,ohlc_total=len(rows))
    started=time.monotonic(); results=[]
    with LOCK: STATE.update(max_workers=workers,fast_done=0,fast_total=len(jobs))
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for offset in range(0,len(jobs),workers):
            temp=thermal_read()
            with LOCK: hot=list(STATE.get('thermal_hot',[]))
            if hot:
                with LOCK: STATE.update(fast_warning='Пауза: '+', '.join(v['name']+' '+str(v['celsius'])+' C' for v in hot),temperature=temp)
                break
            if time.monotonic()-started>180:
                with LOCK: STATE.update(fast_warning='Лимит времени: новые задачи не запускаются')
                break
            futures=[pool.submit(fast_fold,j) for j in jobs[offset:offset+workers]]
            for f in as_completed(futures):
                results.append(f.result())
                temp_now=thermal_read()
                with LOCK: STATE.update(fast_results=list(results),fast_done=len(results),fast_elapsed=round(time.monotonic()-started,1),fast_pids=len(set(v['pid'] for v in results)),fast_cpu=round(sum(v['cpu_seconds'] for v in results),1),temperature=temp_now)
    tmp=ROOT/'lab_v10.tmp'
    tmp.write_text(json.dumps(dict(last=rows[-1][0],coverage=coverage,results=results)))
    tmp.replace(ROOT/'lab_v10.json')
    return results

def publish_report(report):
    token=os.environ.get('SNIPER_GITHUB_TOKEN','').strip()
    if not token:
        with LOCK: STATE['sync_status']='Локально: токен не настроен'
        return
    root='https://api.github.com/repos/Miglayskripton/SNIPER-TradingView'
    def api(path,method='GET',data=None):
        req=urllib.request.Request(root+path,data=json.dumps(data).encode() if data is not None else None,method=method,headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','Content-Type':'application/json','User-Agent':'SNIPER-Mobile'})
        with urllib.request.urlopen(req,timeout=20) as res: return json.load(res)
    try:
        try: api('/git/ref/heads/ai-evolution')
        except urllib.error.HTTPError as e:
            if e.code!=404: raise
            ref=api('/git/ref/heads/feature/sniper-lab-unified-prototype')
            api('/git/refs','POST',dict(ref='refs/heads/ai-evolution',sha=ref['object']['sha']))
        path='/contents/mobile/ai_reports/PROGRESS.json'
        data=dict(message='SNIPER autonomous experiment report',branch='ai-evolution',content=base64.b64encode(json.dumps(report,ensure_ascii=False,indent=2).encode()).decode())
        try: data['sha']=api(path+'?ref=ai-evolution')['sha']
        except urllib.error.HTTPError as e:
            if e.code!=404: raise
        api(path,'PUT',data)
        with LOCK: STATE['sync_status']='Отчёт отправлен в ai-evolution'
    except Exception as e:
        with LOCK: STATE['sync_status']='Ошибка GitHub: '+str(e)

def summarize_history(memory):
    cycles=[]; leaders={}
    if memory.exists():
        with memory.open() as f:
            for line in f:
                try: item=json.loads(line)
                except ValueError: continue
                cycles.append({k:item.get(k) for k in ('cycle','created','last','complete','total','accepted','elapsed','analysis')})
                if not item.get('complete'): continue
                for v in item.get('results',[]):
                    if not v.get('accepted'): continue
                    key=(v['kind'],v['rate'],v['threshold'])
                    old=leaders.get(key,dict(kind=key[0],rate=key[1],threshold=key[2],passes=0,best_net=None))
                    old['passes']+=1
                    old['best_net']=max(v['net'],old['best_net']) if old['best_net'] is not None else v['net']
                    old['last_cycle']=item['cycle']
                    leaders[key]=old
    return dict(cycles=cycles,completed=sum(bool(v['complete']) for v in cycles),tested=sum(v.get('total') or 0 for v in cycles if v['complete']),leaders=sorted(leaders.values(),key=lambda v:(v['passes'],v['best_net']),reverse=True)[:30])

def lab_shadow(db,results):
    db.execute('CREATE TABLE IF NOT EXISTS lab_models(id TEXT PRIMARY KEY, data TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS lab_trials(id TEXT,t INTEGER,price REAL,p REAL,outcome INTEGER,PRIMARY KEY(id,t))')
    db.execute('CREATE TABLE IF NOT EXISTS lab_observations(id TEXT,t INTEGER,p REAL,reason TEXT,PRIMARY KEY(id,t))')
    db.execute('CREATE TABLE IF NOT EXISTS lab_scores(id TEXT,t INTEGER,price REAL,p REAL,outcome INTEGER,PRIMARY KEY(id,t))')
    for v in results:
        if not v.get('accepted') or not v.get('weights'): continue
        key=str(v['kind'])+':'+str(v['rate'])+':'+str(v['threshold'])
        if db.execute('SELECT 1 FROM lab_models WHERE id=?',(key,)).fetchone(): continue
        if db.execute('SELECT count(*) FROM lab_models').fetchone()[0]>=24:
            weakest=db.execute('SELECT m.id FROM lab_models m JOIN lab_trials t ON m.id=t.id GROUP BY m.id HAVING sum(CASE WHEN t.outcome IN (1,-1) THEN 1 ELSE 0 END)>=50 AND sum(CASE WHEN t.outcome IS NULL THEN 1 ELSE 0 END)=0 AND sum(CASE WHEN t.outcome=1 THEN .8 WHEN t.outcome=-1 THEN -1 ELSE 0 END)<0 ORDER BY sum(CASE WHEN t.outcome=1 THEN .8 WHEN t.outcome=-1 THEN -1 ELSE 0 END) LIMIT 1').fetchone()
            if not weakest:
                weakest=db.execute('SELECT m.id FROM lab_models m JOIN lab_scores s ON m.id=s.id WHERE NOT EXISTS (SELECT 1 FROM lab_trials t WHERE t.id=m.id AND t.outcome IS NULL) GROUP BY m.id HAVING count(CASE WHEN s.outcome IN (1,-1) THEN 1 END)>=100 AND sum(CASE WHEN s.outcome IN (1,-1) AND ((s.p>.5 AND s.outcome=1) OR (s.p<.5 AND s.outcome=-1)) THEN 1 ELSE 0 END)*1.0/count(CASE WHEN s.outcome IN (1,-1) THEN 1 END)<.5 ORDER BY avg(CASE WHEN s.outcome IN (1,-1) THEN (s.p-(s.outcome=1))*(s.p-(s.outcome=1)) END) DESC LIMIT 1').fetchone()
            if not weakest:
                # Replace only redundant, inactive models with a different feature family.
                if v['kind']>=12:
                    active=db.execute('SELECT id,data FROM lab_models').fetchall()
                    for old,raw in active:
                        prior=json.loads(raw)
                        if prior['kind']>=12: continue
                        if db.execute('SELECT count(*) FROM lab_trials WHERE id=?',(old,)).fetchone()[0]: continue
                        for peer,peerraw in active:
                            if peer==old or json.loads(peerraw)['kind']!=prior['kind']: continue
                            n,agree=db.execute('SELECT count(*),sum((a.p>.5)=(b.p>.5)) FROM lab_scores a JOIN lab_scores b ON a.t=b.t WHERE a.id=? AND b.id=? AND a.outcome IN (1,-1) AND b.outcome IN (1,-1)',(old,peer)).fetchone()
                            if n>=10 and agree/n>=.95:
                                weakest=(old,);break
                        if weakest: break
            if not weakest: continue
            db.execute('DELETE FROM lab_models WHERE id=?',weakest)
        db.execute('INSERT OR IGNORE INTO lab_models VALUES (?,?)',(key,json.dumps(v)))
    db.commit()

def lab_shadow_worker():
    db=open_db()
    while True:
        try:
            rows=db.execute('SELECT a.t,a.c,b.o,b.h,b.l FROM candles a LEFT JOIN ohlc b ON a.t=b.t ORDER BY a.t DESC LIMIT 61').fetchall()[::-1]
            if len(rows)<61: time.sleep(10);continue
            t,price=rows[-1][:2]
            summary=[]
            for key,raw in db.execute('SELECT id,data FROM lab_models').fetchall():
                v=json.loads(raw)
                for old,entry,p in db.execute('SELECT t,price,p FROM lab_trials WHERE id=? AND outcome IS NULL AND t+180<=?',(key,t)).fetchall():
                    target=db.execute('SELECT c FROM candles WHERE t=?',(old+180,)).fetchone()
                    outcome=2 if target is None else 0 if target[0]==entry else 1 if (target[0]>entry)==(p>.5) else -1
                    db.execute('UPDATE lab_trials SET outcome=? WHERE id=? AND t=?',(outcome,key,old))
                last=db.execute('SELECT max(t) FROM lab_trials WHERE id=?',(key,)).fetchone()[0]
                for old,entry in db.execute('SELECT t,price FROM lab_scores WHERE id=? AND outcome IS NULL AND t+180<=?',(key,t)).fetchall():
                    target=db.execute('SELECT c FROM candles WHERE t=?',(old+180,)).fetchone()
                    outcome=2 if target is None else 1 if target[0]>entry else -1 if target[0]<entry else 0
                    db.execute('UPDATE lab_scores SET outcome=? WHERE id=? AND t=?',(outcome,key,old))
                reason='ожидание новой свечи'; p=None
                if t>v['trained_until'] and t-rows[0][0]==3600 and 60<=time.time()-t<=75:
                    reason='ниже порога'
                    x=lab_vector(rows,v['kind'],60)
                    regime=str(int(abs(x[5])>.5))
                    w=v['regimes'].get(regime,v['weights']) if v['kind']%4>=2 else v['weights']
                    p=predict(w,x)
                    db.execute('INSERT OR IGNORE INTO lab_scores VALUES (?,?,?,?,NULL)',(key,t,price,p))
                    if (last is None or t-last>=180) and abs(p-.5)>=v['threshold']-.5:
                        db.execute('INSERT OR IGNORE INTO lab_trials VALUES (?,?,?,?,NULL)',(key,t,price,p))
                        reason='сигнал'
                elif t-rows[0][0]!=3600: reason='разрыв свечей'
                elif time.time()-t>75: reason='устаревшие данные'
                elif last is not None and t-last<180: reason='ожидание экспирации'
                db.execute('INSERT OR IGNORE INTO lab_observations VALUES (?,?,?,?)',(key,t,p,reason))
                counts=dict(db.execute('SELECT outcome,count(*) FROM lab_trials WHERE id=? GROUP BY outcome',(key,)).fetchall())
                wins=counts.get(1,0);losses=counts.get(-1,0)
                obs=dict(db.execute('SELECT reason,count(*) FROM lab_observations WHERE id=? GROUP BY reason',(key,)).fetchall())
                scored=db.execute('SELECT p,outcome FROM lab_scores WHERE id=? AND outcome IN (1,-1)',(key,)).fetchall()
                correct=sum((p>.5)==(o==1) for p,o in scored if p!=.5)
                n=len(scored)
                brier=sum((p-float(o==1))**2 for p,o in scored)/n if n else None
                summary.append(dict(scored=n,correct=correct,accuracy=round(100*correct/n,2) if n else None,brier=round(brier,5) if brier is not None else None,id=key,wins=wins,losses=losses,draws=counts.get(0,0),pending=counts.get(None,0),net=round(.8*wins-losses,2),reason=reason,probability=p,observations=obs,feed_age=round(time.time()-t)))
            db.commit()
            summary.sort(key=lambda v:(v['scored']>=100,v['scored']>=20,-v['brier'] if v['brier'] is not None else -1),reverse=True)
            with LOCK: STATE.update(lab_shadow=summary,lab_shadow_error='')
        except Exception as e:
            db.rollback()
            with LOCK: STATE['lab_shadow_error']=str(e)
        time.sleep(2)

def calibrated_models_worker():
    # Refit on an early window, calibrate on the next, test frozen on the last.
    db=open_db()
    db.execute('CREATE TABLE IF NOT EXISTS calibrated_v121(id TEXT PRIMARY KEY,data TEXT NOT NULL)')
    db.commit()
    while True:
        try:
            rows=db.execute('SELECT a.t,a.c,b.o,b.h,b.l FROM candles a LEFT JOIN ohlc b ON a.t=b.t ORDER BY a.t DESC LIMIT 24000').fetchall()[::-1]
            if len(rows)<10000:
                time.sleep(30);continue
            end=rows[-1][0]
            if db.execute('SELECT count(*) FROM calibrated_v121').fetchone()[0]:
                time.sleep(60);continue
            c=[r[1] for r in rows]; n=len(c); split=int(n*.6); hold=int(n*.8)
            results=[]
            for kind in (0,2,8,10,11,12,13,14,15,16,17):
                rate=.001
                fitted=fast_fold((rows[:split],kind,rate))
                samples=[]
                for i in range(split,n-3):
                    if rows[i][0]-rows[i-60][0]!=3600 or rows[i+3][0]-rows[i][0]!=180: continue
                    x=lab_vector_close(rows,c,kind,i)
                    w=fitted['regimes'].get(int(abs(x[5])>.5),fitted['weights']) if kind%4>=2 else fitted['weights']
                    p=predict(w,x)
                    if p!=.5: samples.append((i,p,(c[i+3]-c[i])*(1 if p>.5 else -1)))
                calibration=[abs(p-.5) for i,p,d in samples if i+3<hold]
                if not calibration: continue
                calibration.sort()
                thresholds=sorted(set(calibration[int((len(calibration)-1)*q)] for q in (.2,.4,.6,.75,.9)))
                def evaluate(lo,hi,margin):
                    blocks=[[0,0,0] for _ in range(4)];last=-1
                    for i,p,d in samples:
                        if i<lo or i+3>=hi or i<last or abs(p-.5)<margin: continue
                        b=blocks[min(3,4*(i-lo)//max(1,hi-lo))]
                        b[0]+=d>0;b[1]+=d<0;b[2]+=d==0;last=i+3
                    w=sum(b[0] for b in blocks);l=sum(b[1] for b in blocks)
                    return w,l,.8*w-l,blocks
                candidates=[]
                for margin in thresholds:
                    w,l,net,b=evaluate(split,hold,margin)
                    if w+l>=80 and net>0: candidates.append((net,margin))
                if not candidates: continue
                _,margin=max(candidates)
                w,l,net,b=evaluate(hold,n,margin)
                accepted=w+l>=80 and net>0 and sum(x[0]+x[1]>=10 and .8*x[0]-x[1]>0 for x in b)>=3
                v=dict(fitted,threshold=.5+margin,trained_until=end,accepted=accepted,wins=w,losses=l,net=round(net,2),blocks=b,calibrated=True)
                results.append(dict(kind=kind,threshold=v['threshold'],wins=w,losses=l,net=v['net'],accepted=accepted))
                if accepted:
                    key='cal121:'+str(kind)+':'+str(end)
                    db.execute('INSERT OR IGNORE INTO calibrated_v121 VALUES (?,?)',(key,json.dumps(v)))
                    db.commit()
            with LOCK: STATE['calibration_v121']=results
            time.sleep(900)
        except Exception as e:
            db.rollback()
            with LOCK: STATE['calibration_error']=str(e)
            time.sleep(60)

def tick_demo_worker():
    import websocket
    db=open_db()
    db.execute('CREATE TABLE IF NOT EXISTS calibrated_v121(id TEXT PRIMARY KEY,data TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS tick_demo_v12(id TEXT,signal INTEGER,entry_t REAL,entry REAL,p REAL,trade INTEGER,exit_t REAL,exit REAL,outcome INTEGER,PRIMARY KEY(id,signal))')
    db.commit()
    while True:
        ws=None
        try:
            ws=websocket.create_connection('wss://api.derivws.com/trading/v1/options/ws/public',timeout=30)
            ws.send(json.dumps(dict(ticks='frxEURUSD',subscribe=1)))
            last_epoch=0; last_signal=None; last_summary=0
            candle=None
            while True:
                data=json.loads(ws.recv())
                if data.get('error') or data.get('errors'): raise RuntimeError(str(data.get('error') or data.get('errors')))
                tick=data.get('tick')
                if not tick: continue
                epoch=int(tick['epoch']); price=float(tick['quote']); now=time.time()
                if epoch<last_epoch or abs(now-epoch)>10 or not math.isfinite(price) or price<=0: continue
                last_epoch=epoch
                minute=epoch//60*60
                if candle is None: candle=[minute,price,price,price,price,False]
                elif minute>candle[0]:
                    t,o,h,l,c,complete=candle
                    if complete and minute==t+60:
                        db.execute('INSERT OR IGNORE INTO candles VALUES (?,?)',(t,c))
                        db.execute('INSERT OR REPLACE INTO ohlc VALUES (?,?,?,?,?)',(t,o,h,l,c))
                    candle=[minute,price,price,price,price,minute==t+60 and epoch-minute<=5]
                elif minute==candle[0]:
                    candle[2]=max(candle[2],price);candle[3]=min(candle[3],price);candle[4]=price
                for key,signal,entry_t,entry in db.execute('SELECT id,signal,entry_t,entry FROM tick_demo_v12 WHERE outcome IS NULL AND entry_t+180<=?',(epoch,)).fetchall():
                    outcome=2 if epoch-entry_t>190 else 1 if price>entry else -1 if price<entry else 0
                    db.execute('UPDATE tick_demo_v12 SET exit_t=?,exit=?,outcome=? WHERE id=? AND signal=?',(epoch,price,outcome,key,signal))
                if minute!=last_signal and epoch-minute<=10:
                    rows=db.execute('SELECT a.t,a.c,b.o,b.h,b.l FROM candles a LEFT JOIN ohlc b ON a.t=b.t ORDER BY a.t DESC LIMIT 61').fetchall()[::-1]
                    if len(rows)==61 and rows[-1][0]==minute-60 and rows[-1][0]-rows[0][0]==3600:
                        last_signal=minute
                        for key,raw in db.execute('SELECT id,data FROM lab_models UNION ALL SELECT id,data FROM calibrated_v121').fetchall():
                            v=json.loads(raw)
                            if rows[-1][0]<=v['trained_until']: continue
                            x=lab_vector(rows,v['kind'],60)
                            w=v['regimes'].get(str(int(abs(x[5])>.5)),v['weights']) if v['kind']%4>=2 else v['weights']
                            p=predict(w,x)
                            busy=db.execute('SELECT 1 FROM tick_demo_v12 WHERE id=? AND trade=1 AND outcome IS NULL',(key,)).fetchone()
                            trade=int(not busy and abs(p-.5)>=v['threshold']-.5)
                            if time.time()-epoch<=10:
                                db.execute('INSERT OR IGNORE INTO tick_demo_v12 VALUES (?,?,?,?,?,?,NULL,NULL,NULL)',(key,minute,epoch,price,p,trade))
                db.commit()
                if now-last_summary>=5:
                    summary=[]
                    for key, in db.execute('SELECT id FROM lab_models UNION ALL SELECT id FROM calibrated_v121').fetchall():
                        scored=db.execute('SELECT p,trade,outcome FROM tick_demo_v12 WHERE id=?',(key,)).fetchall()
                        valid=[(p,tr,o) for p,tr,o in scored if o in (-1,1)]
                        correct=sum((p>.5)==(o==1) for p,tr,o in valid if p!=.5)
                        wins=sum(tr and p!=.5 and (p>.5)==(o==1) for p,tr,o in valid)
                        losses=sum(tr and (p==.5 or (p>.5)!=(o==1)) for p,tr,o in valid)
                        summary.append(dict(id=key,scored=len(valid),correct=correct,accuracy=round(100*correct/len(valid),2) if valid else None,wins=wins,losses=losses,net=round(.8*wins-losses,2),pending=sum(o is None for p,tr,o in scored),invalid=sum(o==2 for p,tr,o in scored)))
                    with LOCK: STATE.update(tick_demo=summary,tick_epoch=epoch,tick_price=price,tick_age=round(now-epoch,2),tick_error='')
                    last_summary=now
        except Exception as e:
            db.rollback()
            with LOCK: STATE['tick_error']=str(e)
            time.sleep(3)
        finally:
            if ws:
                try: ws.close()
                except Exception: pass

def autonomous_worker():
    db=open_db()
    memory=ROOT/'evolution_reports.jsonl'
    lab_shadow(db,[])
    threading.Thread(target=lab_shadow_worker,daemon=True).start()
    threading.Thread(target=tick_demo_worker,daemon=True).start()
    threading.Thread(target=calibrated_models_worker,daemon=True).start()
    cycle=0; last=0
    if memory.exists():
        try:
            with memory.open() as f:
                for line in f:
                    try:
                        item=json.loads(line);cycle=max(cycle,item['cycle'])
                        if item.get('complete'): last=max(last,item['last'])
                        with LOCK: STATE.update(auto_cycle=cycle,fast_results=item.get('results',[]),auto_accepted=item.get('accepted',0),fast_done=len(item.get('results',[])),fast_total=item.get('total',len(item.get('results',[]))),fast_elapsed=item.get('elapsed'),fast_warning='' if item.get('complete') else 'Предыдущий цикл прерван')
                    except (ValueError,KeyError): pass
        except OSError: pass
    with LOCK: STATE['sync_status']='Ожидание отправки' if os.environ.get('SNIPER_GITHUB_TOKEN') else 'Токен не настроен'
    if cycle and os.environ.get('SNIPER_GITHUB_TOKEN'):
        try: publish_report(item)
        except Exception: pass
    while True:
        try:
            count,latest=db.execute('SELECT count(*),max(t) FROM candles').fetchone()
            with LOCK: STATE.update(auto_wait=0)
            if count<1000 or not latest:
                time.sleep(30);continue
            cycle+=1
            with LOCK: STATE.update(auto_cycle=cycle,fast_running=True,fast_warning='',fast_error='',fast_results=[])
            results=fast_replay(db)
            lab_shadow(db,results)
            with LOCK: complete=STATE.get('fast_done',0)==STATE.get('fast_total',-1) and bool(results)
            with LOCK:
                total=STATE.get('fast_total',0); elapsed=STATE.get('fast_elapsed',0)
                comparison=STATE.get('historical_comparison',{})
            saved=db.execute('SELECT data FROM evolution WHERE id=1').fetchone()
            if saved:
                snapshot=json.loads(saved[0])
                comparison=historical_compare(db,snapshot)
                with LOCK: STATE['historical_comparison']=comparison
            with LOCK:
                online={k:STATE.get(k) for k in ('generation','online_learned','trial_count','candidate_net','base_net','live_wins','live_losses','live_draws','feed_error')}
            analysis=dict(no_selection=sum(v.get('threshold') is None for v in results),failed_control=sum(v.get('threshold') is not None and not v.get('accepted') for v in results),passed=sum(bool(v.get('accepted')) for v in results))
            report=dict(cycle=cycle,last=latest,complete=complete,results=results,accepted=analysis['passed'],created=int(time.time()),total=total,elapsed=elapsed,analysis=analysis,comparison=comparison)
            with LOCK: STATE['auto_analysis']=analysis
            report.update(online=online,version='12.2')
            with memory.open('a') as f: f.write(json.dumps(report)+'\n')
            with LOCK: STATE.update(fast_running=False,fast_results=results,auto_accepted=report['accepted'])
            if complete: last=latest
            history=summarize_history(memory)
            report.update(history=history,online=online,version='12.2',shadow=STATE.get('lab_shadow',[]),shadow_error=STATE.get('lab_shadow_error',''),feed_closed_age=STATE.get('feed_closed_age'),tick_demo=STATE.get('tick_demo',[]),tick_epoch=STATE.get('tick_epoch'),tick_age=STATE.get('tick_age'),tick_error=STATE.get('tick_error',''),calibration=STATE.get('calibration_v121',[]),calibration_error=STATE.get('calibration_error',''))
            with LOCK: STATE['lab_history']=history
            publish_report(report)
            time.sleep(5 if complete else 180)
        except Exception as e:
            db.rollback()
            with LOCK: STATE.update(fast_running=False,fast_error=str(e))
            time.sleep(60)

def telemetry_worker():
    while True:
        try:
            thermal_read()
            workers=min(8,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1))
            rss=None
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:'): rss=round(int(line.split()[1])/1024,1)
            with LOCK: STATE.update(max_workers=workers,main_rss=rss)
        except Exception: pass
        time.sleep(10)

def historical_compare(db,ev):
    # Frozen candidate and base, chronological holdout; no live counters changed.
    rows=db.execute('SELECT t,c FROM candles ORDER BY t').fetchall()
    ts=[r[0] for r in rows]; c=[r[1] for r in rows]
    start=max(14,int(ev.get('historical_candidate_size',len(c))*.8))
    threshold=ev['model']['threshold']
    result={}
    for name,w in [('base',ev['model']['weights']),('candidate',ev['candidate'])]:
        wins=losses=draws=0; last=-1; checked=0
        for i in range(max(start,len(c)-360),len(c)-3):
            if ts[i]-ts[i-14]!=840 or ts[i+3]-ts[i]!=180: continue
            checked+=1
            p=predict(w,features(c,i))
            if i>=last and abs(p-.5)>=threshold-.5:
                d=(c[i+3]-c[i])*(1 if p>.5 else -1)
                wins+=d>0; losses+=d<0; draws+=d==0; last=i+3
            if checked>=300: break
        result[name]=dict(checked=checked,wins=wins,losses=losses,draws=draws,net=round(.8*wins-losses,2))
    return result

def worker():
    db=open_db()
    db.execute('CREATE TABLE IF NOT EXISTS candles(t INTEGER PRIMARY KEY,c REAL NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS ohlc(t INTEGER PRIMARY KEY,o REAL,h REAL,l REAL,c REAL)')
    db.execute('CREATE TABLE IF NOT EXISTS live_predictions(t INTEGER PRIMARY KEY,price REAL,score REAL,direction INTEGER,outcome INTEGER)')
    db.execute('CREATE TABLE IF NOT EXISTS generations(t INTEGER PRIMARY KEY,model TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS evolution(id INTEGER PRIMARY KEY, data TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS trials(t INTEGER PRIMARY KEY,price REAL,x TEXT,p REAL,q REAL,g INTEGER,outcome INTEGER)')
    db.commit()
    saved=db.execute('SELECT data FROM evolution WHERE id=1').fetchone()
    ev=json.loads(saved[0]) if saved else None
    def save():
        db.execute('INSERT OR REPLACE INTO evolution VALUES (1,?)',(json.dumps(ev),));db.commit()
    try:
        download(db)
    except Exception as e:
        db.rollback()
        with LOCK: STATE['history_error']=str(e)
    try:
        cached=ROOT/'research_v8.json'
        if cached.exists():
            report=json.loads(cached.read_text())
            with LOCK: STATE.update(research=report['report'],research_cached=True,progress=100,research_eta=0)
        else: research(db)
    except Exception as e:
        with LOCK: STATE['research_error']=str(e)
    if ev is not None and ev.get('historical_candidate_size',0)<db.execute('SELECT count(*) FROM candles').fetchone()[0]-1000:
        try:
            candidate=train(db,publish=False)
            ev['candidate']=candidate['weights'][:]
            ev['historical_candidate_size']=candidate['candles']
            ev['comparison_id']=ev.get('comparison_id',ev['generation'])+1
            for key in ('n','base_error','candidate_error','base_net','candidate_net','base_trades','candidate_trades'): ev[key]=0
            save()
            with LOCK: STATE.update(candidate_history=candidate['learned'],candidate_test=candidate['net'])
        except Exception as e:
            with LOCK: STATE['candidate_error_text']=str(e)
    if ev is not None:
        try:
            comparison=historical_compare(db,ev)
            with LOCK: STATE.update(historical_comparison=comparison)
        except Exception as e:
            with LOCK: STATE['comparison_error']=str(e)
    while True:
        try:
            if ev is None:
                try: download(db)
                except Exception as e:
                    with LOCK: STATE['feed_error']=str(e)
                model=train(db)
                ev=dict(model=model,candidate=model['weights'][:],generation=1,learned=0,n=0,base_error=0.,candidate_error=0.,base_net=0.,candidate_net=0.,base_trades=0,candidate_trades=0)
                save()
            model=ev['model']
            download(db,live=True)
            rows=db.execute('SELECT t,c FROM candles ORDER BY t DESC LIMIT 18').fetchall()[::-1]
            latest=rows[-1][0]
            for t,price,xs,p,q,g in db.execute('SELECT t,price,x,p,q,g FROM trials WHERE outcome IS NULL AND t+180<=? ORDER BY t',(latest,)).fetchall():
                target=db.execute('SELECT c FROM candles WHERE t=?',(t+180,)).fetchone()
                outcome=2 if target is None else 1 if target[0]>price else -1 if target[0]<price else 0
                db.execute('UPDATE trials SET outcome=? WHERE t=?',(outcome,t))
                if outcome not in (-1,1) or g!=ev.get('comparison_id',ev['generation']): continue
                y=float(outcome==1); x=json.loads(xs)
                ev['n']+=1
                ev['base_error']+=(p-y)**2;ev['candidate_error']+=(q-y)**2
                for name,prob in [('base',p),('candidate',q)]:
                    if abs(prob-.5)>=model['threshold']-.5:
                        ev[name+'_trades']+=1
                        ev[name+'_net']+=.8 if (prob>.5)==bool(y) else -1
                w=ev['candidate']; pred=predict(w,x)
                ev['candidate']=[max(-3,min(3,v+.01*((y-pred)*f-.002*v))) for v,f in zip(w,x)]
                ev['learned']+=1
            if ev['n']>=300 and ev['candidate_trades']>=50 and ev['candidate_error']<.98*ev['base_error'] and ev['candidate_net']>max(0,ev['base_net']):
                model=dict(model,weights=ev['candidate'][:])
                ev['comparison_id']=ev.get('comparison_id',ev['generation'])+1
                ev['model']=model;ev['generation']+=1
                db.execute('INSERT OR REPLACE INTO generations VALUES (?,?)',(int(time.time()),json.dumps(model)))
                for key in ('n','base_error','candidate_error','base_net','candidate_net','base_trades','candidate_trades'): ev[key]=0
            for t,price,direction in db.execute('SELECT t,price,direction FROM live_predictions WHERE outcome IS NULL AND t+180<=?',(latest,)).fetchall():
                target=db.execute('SELECT c FROM candles WHERE t=?',(t+180,)).fetchone()
                outcome=2 if target is None else (1 if direction*(target[0]-price)>0 else -1 if direction*(target[0]-price)<0 else 0)
                db.execute('UPDATE live_predictions SET outcome=? WHERE t=?',(outcome,t))
            if len(rows)>=15 and rows[-1][0]-rows[-15][0]==840 and 60<=time.time()-latest<150:
                x=features([v[1] for v in rows],len(rows)-1)
                p=predict(model['weights'],x);q=predict(ev['candidate'],x)
                db.execute('INSERT OR IGNORE INTO trials VALUES (?,?,?,?,?,?,NULL)',(latest,rows[-1][1],json.dumps(x),p,q,ev.get('comparison_id',ev['generation'])))
                prev=db.execute('SELECT max(t) FROM live_predictions').fetchone()[0]
                if (prev is None or latest-prev>=180) and abs(p-.5)>=model['threshold']-.5:
                    db.execute('INSERT OR IGNORE INTO live_predictions VALUES (?,?,?,?,NULL)',(latest,rows[-1][1],p,1 if p>.5 else -1))
            save()
            export(model['weights'],model['threshold'])
            counts=dict(db.execute('SELECT outcome,count(*) FROM live_predictions GROUP BY outcome').fetchall())
            with LOCK: STATE.update(model,status='Онлайн: самообучение кандидата',progress=100,live_wins=counts.get(1,0),live_losses=counts.get(-1,0),live_draws=counts.get(0,0),live_pending=counts.get(None,0),candles=db.execute('SELECT count(*) FROM candles').fetchone()[0],feed_error='',generation=ev['generation'],online_learned=ev['learned'],trial_count=ev['n'],candidate_net=round(ev['candidate_net'],2),base_net=round(ev['base_net'],2))
        except Exception as e:
            db.rollback()
            saved=db.execute('SELECT data FROM evolution WHERE id=1').fetchone()
            ev=json.loads(saved[0]) if saved else None
            with LOCK: STATE.update(status='Ожидание данных',feed_error=str(e))
        time.sleep(max(1,60-time.time()%60+1))
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/export':
            p=ROOT/'SNIPER_AI_EXPORT.pine'
            if not p.exists(): self.send_error(404);return
            body=p.read_bytes();typ='text/plain'
        elif self.path=='/status':
            with LOCK: body=json.dumps(STATE,ensure_ascii=False).encode()
            typ='application/json'
        else:
            body="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SNIPER</title><style>
*{box-sizing:border-box}body{margin:0;background:#0b1018;color:#e8eef8;font:14px system-ui,sans-serif}main,header{max-width:760px;margin:auto;padding:14px}header{display:flex;justify-content:space-between;align-items:center}h1{font-size:21px;margin:0}small,.muted{color:#9baac0}h2{font-size:17px;margin:12px 0}nav{position:sticky;top:0;z-index:2;background:#101824;display:flex;justify-content:center;gap:3px;padding:7px 4px}button,a.action{font:inherit;color:#cbd8eb;background:#192538;border:0;border-radius:9px;padding:10px 6px;text-decoration:none;cursor:pointer}nav button{flex:1;max-width:150px;font-size:12px}button.active{background:#245c99;color:white}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.tile,details,.panel{background:#131e2c;border:1px solid #253247;border-radius:12px;padding:12px;margin-bottom:8px;overflow-wrap:anywhere}.tile strong{display:block;font-size:23px;margin-top:5px;font-variant-numeric:tabular-nums}.good{color:#65dba5}.bad{color:#ff9292}.line{display:flex;justify-content:space-between;gap:10px;padding:7px 0;border-bottom:1px solid #253247}.line span:last-child{text-align:right}progress{width:100%;height:9px;accent-color:#60a5fa}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}section[hidden]{display:none}.pill{font-size:11px;border:1px solid #3b526e;padding:5px 8px;border-radius:20px}footer{padding:10px;color:#9baac0;text-align:center}a{color:#91caff}
</style><header><div><h1>SNIPER <span class="muted">12.2</span></h1><small>EURUSD · 1 мин · прогноз 3 мин</small></div><span class="pill">ДЕМО</span></header><nav id="nav"></nav><main id="main"></main><div style="text-align:center"><a class="action" href="/status">Полный отчёт</a> <button id="copy">Скопировать отчёт</button></div><footer id="connection">Подключение...</footer><script>
const tabs=['Главная','Обучение','Статистика','Система','GitHub'];let current=0,d={};const E=id=>document.getElementById(id);const esc=v=>String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const fmt=v=>typeof v==='number'?v.toLocaleString('ru-RU',{maximumFractionDigits:2}):v??'—';const acc=(w,l)=>w+l?100*w/(w+l):null;const pct=v=>v==null?'—':fmt(v)+'%';const tile=(k,v,cls='')=>'<div class="tile"><small>'+esc(k)+'</small><strong class="'+cls+'">'+esc(fmt(v))+'</strong></div>';const grid=(...v)=>'<div class="grid">'+v.join('')+'</div>';const line=(k,v)=>'<div class="line"><span class="muted">'+esc(k)+'</span><span>'+esc(fmt(v))+'</span></div>';const panel=(t,v)=>'<div class="panel"><h2>'+esc(t)+'</h2>'+v+'</div>';const bar=(n,m)=>'<progress value="'+Number(n||0)+'" max="'+Math.max(1,Number(m||1))+'"></progress>';const sign=v=>v>0?'good':v<0?'bad':'';const details=(id,t,v)=>'<details id="'+id+'"><summary>'+esc(t)+'</summary>'+v+'</details>';const record=m=>[m.wins||0,m.losses||0,m.draws||0].join(' / ');const temp=k=>{let a=(d.thermal_sensors||[]).filter(v=>v.kind===k).map(v=>v.celsius);return a.length?fmt(Math.max(...a))+' °C':'—'};
E('nav').innerHTML=tabs.map((t,i)=>'<button data-tab="'+i+'">'+t+'</button>').join('');E('nav').onclick=e=>{if(e.target.dataset.tab!==undefined){current=Number(e.target.dataset.tab);render()}};
function render(){let opened=[...document.querySelectorAll('details[open]')].map(e=>e.id);let w=d.wins||0,l=d.losses||0,lw=d.live_wins||0,ll=d.live_losses||0;let state=d.fast_running?'Выполняется':d.fast_warning?'Прерван':d.fast_results?'Завершён':'Ожидание';let pages=[
panel('Состояние',esc(d.status)+bar(d.progress,100))+panel('Поток котировок V12',line('Цена',d.tick_price)+line('Задержка, сек',d.tick_age)+line('Ошибка',d.tick_error||'Нет')+line('Оценено прогнозов',(d.tick_demo||[]).reduce((a,m)=>a+m.scored,0)))+grid(tile('Точность на истории',pct(acc(w,l))),tile('Итог на истории',d.net,sign(d.net)),tile('Онлайн точность',pct(acc(lw,ll))),tile('Свечей в памяти',d.candles))+panel('Самообучение',line('Поколение',d.generation)+line('Автоцикл',d.auto_cycle)+line('Проверено онлайн',(d.trial_count||0)+' / 300')+bar(d.trial_count,300)+line('Устойчивая модель',d.selected?'Отобрана':'Не найдена'))+'<a class="action" href="/export">Код для Goldwick</a>',
grid(tile('Автоцикл',d.auto_cycle),tile('Онлайн примеров',d.online_learned),tile('Прошли контроль',d.auto_accepted),tile('Обучающих примеров',d.learned))+panel('Исследование',line('Статус',state)+line('Тесты',(d.fast_done||0)+' / '+(d.fast_total||0))+bar(d.fast_done,d.fast_total)+line('Время, сек',d.fast_elapsed)+line('До нового цикла, рыночных сек',d.auto_wait)+line('Без отбора',d.auto_analysis?.no_selection)+line('Не прошли контроль',d.auto_analysis?.failed_control)+line('История кандидата',d.candidate_history)+line('Полные свечи OHLC',(d.ohlc_count||0)+' / '+(d.ohlc_total||0)))+details('experiments','Результаты экспериментов ('+(d.fast_results||[]).length+')',(d.fast_results||[]).map(m=>line('Модель '+(m.kind+1)+' · шаг '+m.rate,record(m)+' | '+fmt(m.net)+' | '+(m.accepted?'Прошла':'Не прошла'))).join('')),
grid(tile('Победы онлайн',lw,'good'),tile('Поражения онлайн',ll,'bad'),tile('Кандидат онлайн',d.candidate_net,sign(d.candidate_net)),tile('База онлайн',d.base_net,sign(d.base_net)))+panel('Историческая проверка',Object.entries(d.historical_comparison||{}).map(([k,m])=>line(k==='base'?'База':'Кандидат',record(m)+' | итог '+fmt(m.net))).join('')+line('Победы / поражения / ничьи',record(d))+line('Ничьи онлайн',d.live_draws)+line('Порог',d.threshold))+details('research','Исторический тренажёр',(d.research||[]).filter(m=>m.wins+m.losses>=30).sort((a,b)=>b.net-a.net).slice(0,5).map(m=>line(m.name+' · '+m.threshold,pct(m.accuracy)+' | '+fmt(m.net))).join('')+line('Контроль',d.selected&&d.holdout?'Проведён':'Не проводился')),
grid(tile('Процессор',temp('cpu')),tile('Аккумулятор',temp('battery')),tile('Графический чип',temp('gpu')),tile('Лимит процессов',d.max_workers))+panel('Производительность',line('Цель памяти','2048 МБ')+line('Память основного процесса, МБ',d.main_rss)+line('Процессы с результатом',d.fast_pids)+line('Время процессора, сек',d.fast_cpu)+line('Скорость, свечей/с',d.research_speed)+line('Предупреждение',d.fast_warning||'Нет'))+details('sensors','Все датчики ('+(d.thermal_sensors||[]).length+')',(d.thermal_sensors||[]).map(v=>line(v.name,fmt(v.celsius)+' °C')).join(''))+details('errors','Диагностика',Object.entries(d).filter(([k,v])=>k.includes('error')&&v).map(([k,v])=>line(k,v)).join('')||'Нет ошибок'),
panel('Синхронизация',line('Статус',d.sync_status||'Ожидание')+line('Ветка','ai-evolution')+line('Цикл',d.auto_cycle)+line('Завершено циклов',d.lab_history?.completed)+line('Проверено вариантов',d.lab_history?.tested))+details('leaders','Лучшие варианты за всё время',(d.lab_history?.leaders||[]).map(m=>line('Модель '+(m.kind+1)+' · '+m.rate,'Проходов '+m.passes+' | лучший итог '+fmt(m.best_net))).join(''))+'<a class="action" href="https://github.com/Miglayskripton/SNIPER-TradingView/tree/ai-evolution">Открыть отчёты</a>'
];E('main').innerHTML=pages[current];opened.forEach(id=>{if(E(id))E(id).open=true});[...E('nav').children].forEach((b,i)=>b.classList.toggle('active',i===current))}
E('copy').onclick=async()=>{try{await navigator.clipboard.writeText(JSON.stringify(d,null,2));E('copy').textContent='Скопировано'}catch(e){location.href='/status'}};async function tick(){try{let r=await fetch('/status',{cache:'no-store'});if(!r.ok)throw Error();d=await r.json();render();E('connection').textContent='Связь активна · '+new Date().toLocaleTimeString('ru-RU')}catch(e){E('connection').textContent='Нет связи с SNIPER'}finally{setTimeout(tick,2000)}}render();tick();
</script></html>""".encode();typ='text/html'
        self.send_response(200);self.send_header('Content-Type',typ+'; charset=utf-8');self.end_headers();self.wfile.write(body)
if __name__=='__main__':
    init_db()
    threading.Thread(target=worker,daemon=True).start()
    threading.Thread(target=autonomous_worker,daemon=True).start()
    threading.Thread(target=telemetry_worker,daemon=True).start()
    print('http://127.0.0.1:8765',flush=True)
    ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()
