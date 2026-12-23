import numpy as np
from pesq import pesq
from pystoi import stoi

def align(a,b):
    n=min(len(a),len(b)); return np.asarray(a[:n],np.float64),np.asarray(b[:n],np.float64)

def si_sdr(clean,estimate,eps=1e-8):
    clean,estimate=align(clean,estimate); clean-=clean.mean(); estimate-=estimate.mean(); scale=np.dot(estimate,clean)/(np.dot(clean,clean)+eps); target=scale*clean; err=estimate-target
    return 10*np.log10((np.sum(target**2)+eps)/(np.sum(err**2)+eps))

def compute_metrics(clean,estimate,sr=16000):
    clean,estimate=align(clean,estimate); out={}
    try: out['pesq']=float(pesq(sr,clean,estimate,'wb' if sr==16000 else 'nb'))
    except Exception: out['pesq']=np.nan
    try: out['stoi']=float(stoi(clean,estimate,sr,extended=False))
    except Exception: out['stoi']=np.nan
    try: out['estoi']=float(stoi(clean,estimate,sr,extended=True))
    except Exception: out['estoi']=np.nan
    out['si_sdr']=float(si_sdr(clean,estimate)); return out
