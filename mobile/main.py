import csv, json, math, os, sqlite3, urllib.request, datetime, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DB=ROOT/'memory.sqlite3'
LOCK=threading.Lock()
STATE={'status':'Загрузка','progress':0}
def sigmoid(z): return 1/(1+math.exp(-max(-20,min(20,z))))
def features(c,i):
    a=max(sum(abs(c[j]-c[j-1]) for j in range(i-13,i+1))/14,1e-8)
    return [1.0]+[max(-4,min(4,(c[i]-c[i-k])/(a*math.sqrt(k)))) for k in (1,3,5,10,14)]
def predict(w,x): return sigmoid(sum(a*b for a,b in zip(w,x)))
def download():
    # Yahoo Finance public endpoint: recent M1 history, not a guaranteed feed.
    url='https://query1.finance.yahoo.com/v8/finance/chart/EURUSD=X?interval=1m&range=7d'
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(req,timeout=30) as f: r=json.load(f)['chart']['result'][0]
    return [(int(t),float(c)) for t,c in zip(r['timestamp'],r['indicators']['quote'][0]['close']) if c is not None and t+60<=time.time()]
def ingest(db,rows):
    db.executemany('INSERT OR IGNORE INTO candles VALUES (?,?)',rows);db.commit()
def train(db):
    rows=db.execute('SELECT t,c FROM candles ORDER BY t').fetchall()
    ts=[r[0] for r in rows]; c=[r[1] for r in rows]
    if len(c)<200: raise ValueError('Нужно минимум 200 свечей')
    split=int(len(c)*.7); w=[0.0]*6; pending=[]; wins=losses=draws=0; bw=bl=0; last=-1; base_last=-1; learned=0
    for i in range(14,len(c)):
        if pending and pending[0][0]==i:
            _,j,x,p=pending.pop(0)
            if ts[i]-ts[j]==180 and c[i]!=c[j] and i<split:
                y=float(c[i]>c[j]); e=p-y
                w=[max(-3,min(3,v+.015*((y-p)*a-.001*v))) for v,a in zip(w,x)];learned+=1
        if ts[i]-ts[i-14]!=840: continue
        x=features(c,i);p=predict(w,x)
        if i+3<len(c):
            pending.append((i+3,i,x,p))
            if i>=split and ts[i+3]-ts[i]==180:
                if i>=last and abs(p-.5)>=.03:
                    outcome=(c[i+3]-c[i])*(1 if p>.5 else -1)
                    wins+=outcome>0;losses+=outcome<0;draws+=outcome==0;last=i+3
                if i>=base_last and c[i]!=c[i-3]:
                    o=(c[i+3]-c[i])*(1 if c[i]>c[i-3] else -1)
                    bw+=o>0;bl+=o<0;base_last=i+3
        if i%500==0:
            with LOCK: STATE.update(status='Обучение',progress=int(100*i/len(c)))
    model={'weights':w,'learned':learned,'wins':wins,'losses':losses,'draws':draws,'baseline_wins':bw,'baseline_losses':bl,'candles':len(c),'split_time':ts[split]}
    (ROOT/'model.json').write_text(json.dumps(model))
    export(w)
    with LOCK: STATE.update(model,status='Готово: исторический тест',progress=100,score=round(predict(w,features(c,len(c)-1))*100,2))
def export(w):
    terms=' + '.join(f'({int(round(v*100000000))}/100000000)*x{k}' for k,v in enumerate(w))
    lines=['//@version=6','indicator("SNIPER AI MOBILE | EXPORT",overlay=true)','a=math.max(ta.sma(math.abs(close-close[1]),14),0.00000001)','x0=1.0']
    for n,k in enumerate((1,3,5,10,14),1): lines.append(f'x{n}=math.max(-4,math.min(4,(close-close[{k}])/(a*math.sqrt({k}))))')
    lines+=['z='+terms,'p=1/(1+math.exp(-math.max(-20,math.min(20,z))))','var int untilBar=0','ok=timeframe.isminutes and timeframe.multiplier==1 and time-time[14]==840000 and barstate.isconfirmed and bar_index>=untilBar','up=ok and p>=0.53','dn=ok and p<=0.47','untilBar := (up or dn) ? bar_index+3 : untilBar','plotshape(up,style=shape.triangleup,location=location.belowbar,color=color.lime,size=size.tiny)','plotshape(dn,style=shape.triangledown,location=location.abovebar,color=color.red,size=size.tiny)']
    (ROOT/'SNIPER_AI_EXPORT.pine').write_text('\n'.join(lines)+'\n')
def worker():
    db=sqlite3.connect(DB);db.execute('CREATE TABLE IF NOT EXISTS candles(t INTEGER PRIMARY KEY,c REAL NOT NULL)')
    try:
        path=ROOT/'history.csv'
        if path.exists():
            with path.open() as f: ingest(db,[(int(r['timestamp']),float(r['close'])) for r in csv.DictReader(f)])
        try: ingest(db,download())
        except Exception as e:
            with LOCK: STATE['feed_error']=str(e)
        train(db)
    except Exception as e:
        with LOCK: STATE.update(status='Ошибка: '+str(e))
    finally: db.close()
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
            body="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><style>body{background:#10141c;color:#eee;font:16px sans-serif;padding:16px}a{color:#7dd3fc}pre{white-space:pre-wrap}</style><h2>SNIPER AI MOBILE</h2><p>EURUSD · M1 · 3 минуты · ДЕМО</p><pre id=s></pre><a href=/export>Код для Goldwick</a><script>async function tick(){let r=await fetch('/status');document.getElementById('s').textContent=JSON.stringify(await r.json(),null,2)}tick();setInterval(tick,2000)</script>""".encode();typ='text/html'
        self.send_response(200);self.send_header('Content-Type',typ+'; charset=utf-8');self.end_headers();self.wfile.write(body)
if __name__=='__main__':
    threading.Thread(target=worker,daemon=True).start()
    print('http://127.0.0.1:8765',flush=True)
    ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()
