"""V13 research scheduling and prospective model registry."""
import sqlite3
import json
import time
import hashlib
from pathlib import Path
import numpy as np
from research_v13 import research, score

ENGINE_VERSION = '13.0-alpha1'

def connect(path):
    db=sqlite3.connect(path,timeout=30)
    db.execute('PRAGMA busy_timeout=30000')
    return db

def initialize(path):
    with connect(path) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript("""
        CREATE TABLE IF NOT EXISTS research_runs(
            id TEXT PRIMARY KEY, created REAL, result TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS candidates(
            id TEXT PRIMARY KEY, created REAL, trained_until INTEGER,
            model TEXT NOT NULL, state TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS forecasts(
            model_id TEXT, epoch INTEGER, entry REAL, direction INTEGER,
            exit_epoch INTEGER, outcome INTEGER,
            PRIMARY KEY(model_id,epoch));
        """)

def run_research(path,rows,workers=3):
    rows=np.asarray(rows,dtype=float)
    if len(rows)<2000 or rows.ndim!=2 or rows.shape[1]!=2:
        raise ValueError('invalid history')
    if not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0):
        raise ValueError('unordered or invalid history')
    key=hashlib.sha256(ENGINE_VERSION.encode()+rows.tobytes()).hexdigest()
    with connect(path) as db:
        previous=db.execute('SELECT result FROM research_runs WHERE id=?',(key,)).fetchone()
    if previous:
        return dict(json.loads(previous[0]),cached=True)
    result=research(rows,workers)
    with connect(path) as db:
        db.execute('INSERT OR IGNORE INTO research_runs VALUES(?,?,?)',(key,time.time(),json.dumps(result,allow_nan=False)))
        for model in result['results']:
            if model.get('accepted'):
                db.execute('INSERT OR IGNORE INTO candidates VALUES(?,?,?,?,?)',
                    (key+':'+model['kind'],time.time(),int(rows[-1,0]),json.dumps(model,allow_nan=False),'shadow'))
    return dict(result,cached=False)

def record_forecast(path,model_id,epoch,entry,features):
    if not np.isfinite(entry) or entry<=0 or abs(time.time()-epoch)>10:
        return False
    with connect(path) as db:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT model,trained_until,state FROM candidates WHERE id=?',(model_id,)).fetchone()
        if not row or epoch<=row[1]+60 or row[2] not in ('shadow','qualified'):
            return False
        if db.execute('SELECT 1 FROM forecasts WHERE model_id=? AND outcome IS NULL',(model_id,)).fetchone():
            return False
        model=json.loads(row[0])
        value=float(score(np.asarray(features,dtype=float).reshape(1,-1),np.asarray(model['weights']),model['kind'])[0])
        if not np.isfinite(value) or abs(value)<model['threshold'] or value==0:
            return False
        cur=db.execute('INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,NULL,NULL)',(model_id,epoch,entry,1 if value>0 else -1))
        return cur.rowcount==1

def settle(path,epoch,price):
    if not np.isfinite(price) or price<=0 or abs(time.time()-epoch)>10:
        return
    with connect(path) as db:
        db.execute('BEGIN IMMEDIATE')
        pending=db.execute('SELECT model_id,epoch,entry,direction FROM forecasts WHERE outcome IS NULL AND epoch<=?',(epoch-180,)).fetchall()
        for mid,start,entry,direction in pending:
            outcome=2 if epoch>start+190 else int(np.sign(price-entry))*direction
            db.execute('UPDATE forecasts SET exit_epoch=?,outcome=? WHERE model_id=? AND epoch=? AND outcome IS NULL',(epoch,outcome,mid,start))

def review(path):
    report=[]
    with connect(path) as db:
        for mid,state in db.execute('SELECT id,state FROM candidates').fetchall():
            counts=dict(db.execute('SELECT outcome,count(*) FROM forecasts WHERE model_id=? GROUP BY outcome',(mid,)).fetchall())
            w,l=counts.get(1,0),counts.get(-1,0)
            n=w+l
            p=w/n if n else 0
            z=1.96
            lower=(p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n) if n else 0
            if n>=100:
                state='qualified' if lower>1/1.8 else ('rejected' if .8*w-l<0 else 'shadow')
                db.execute('UPDATE candidates SET state=? WHERE id=?',(state,mid))
            report.append(dict(id=mid,state=state,wins=w,losses=l,draws=counts.get(0,0),invalid=counts.get(2,0),net=round(.8*w-l,2),wilson_lower=float(lower)))
    return report
