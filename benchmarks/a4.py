# A4: bellek bütçesi eğrisi. Yöntem × tampon-boyutu -> (ACC, bayt/örnek).
# Ham piksel = 784 B (uint8, gerçekçi); B1 int4 latent = 252 B. Sabit BAYT
# bütçesinde: ham az örnek, latent ~3× fazla örnek saklayabilir.
import sys, json, numpy as np
from snn_scaled import ScaledSNN, latency_encode, load_mnist, onehot
F=np.float32
TASKS=[(0,1),(2,3),(4,5),(6,7),(8,9)]; N_PER=4000; EPOCHS=3; BATCH=100; T=20
method=sys.argv[1]; CAP=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
Xtr,ytr,Xte,yte=load_mnist(); rng=np.random.default_rng(seed)
dm=np.zeros(T); dm[T//2:]=1.0
def td(c):
    m=np.isin(ytr,c);X,y=Xtr[m],ytr[m];idx=rng.choice(len(X),min(N_PER,len(X)),replace=False);return X[idx],y[idx]
class Res:
    def __init__(s,cap,sd):s.cap=cap;s.X=[];s.y=[];s.rng=np.random.default_rng(sd);s.seen=0
    def add(s,X,y):
        for i in range(len(X)):
            s.seen+=1
            if len(s.X)<s.cap:s.X.append(X[i]);s.y.append(y[i])
            else:
                j=s.rng.integers(0,s.seen)
                if j<s.cap:s.X[j]=X[i];s.y[j]=y[i]
    def sample(s,k):
        if not s.X:return None,None
        idx=s.rng.integers(0,len(s.X),k);return np.stack([s.X[i] for i in idx]),np.array([s.y[i] for i in idx])
class QRes(Res):
    def __init__(s,cap,sd,dim=500,bits=4):super().__init__(cap,sd);s.dim=dim;s.bits=bits
    def _e(s,f):
        L=(1<<s.bits)-1;sc=float(f.max())
        return (np.zeros(s.dim,np.uint8),np.float16(0)) if sc<=0 else (np.round(f/sc*L).astype(np.uint8),np.float16(sc))
    def add(s,Ff,y,cur_n):
        for i in range(len(Ff)):
            fp=np.zeros(s.dim,F);fp[:cur_n]=Ff[i];s.seen+=1
            e=s._e(fp)
            if len(s.X)<s.cap:s.X.append(e);s.y.append(int(y[i]))
            else:
                j=s.rng.integers(0,s.seen)
                if j<s.cap:s.X[j]=e;s.y[j]=int(y[i])
    def sample(s,k):
        if not s.X:return None,None
        idx=s.rng.integers(0,len(s.X),k);L=(1<<s.bits)-1
        fs=np.stack([s.X[i][0].astype(F)*(np.float32(s.X[i][1])/L) for i in idx]);return fs,np.array([s.y[i] for i in idx])

def eval_all(fn): return fn(Xte,yte)

# --- MLP ---
class MLP:
    def __init__(s,h=400,lr=1e-3,sd=0):
        r=np.random.default_rng(sd);s.W1=r.normal(0,np.sqrt(2/784),(784,h)).astype(F);s.b1=np.zeros(h,F)
        s.W2=r.normal(0,np.sqrt(2/h),(h,10)).astype(F);s.b2=np.zeros(10,F);s.lr=lr
        s.P=[s.W1,s.b1,s.W2,s.b2];s.m=[np.zeros_like(p) for p in s.P];s.v=[np.zeros_like(p) for p in s.P];s.t=0
    def fwd(s,X):h=np.maximum(X@s.W1+s.b1,0);return h,h@s.W2+s.b2
    def grad(s,X,y):
        B=len(X);h,lo=s.fwd(X);p=np.exp(lo-lo.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        d=(p-onehot(y,10))/B;gW2=h.T@d;gb2=d.sum(0);dh=(d@s.W2.T)*(h>0);return[X.T@dh,dh.sum(0),gW2,gb2]
    def step(s,g):
        s.t+=1
        for p,gg,m,v in zip(s.P,g,s.m,s.v):
            m[:]=0.9*m+0.1*gg;v[:]=0.999*v+0.001*gg*gg
            p-=s.lr*(m/(1-0.9**s.t))/(np.sqrt(v/(1-0.999**s.t))+1e-8)
    def acc(s,X,y):_,lo=s.fwd(X);return float((lo.argmax(1)==y).mean())

def run_mlp():
    net=MLP(sd=seed);buf=Res(CAP,seed)
    for c in TASKS:
        X,y=td(c)
        for ep in range(EPOCHS):
            o=rng.permutation(len(X))
            for i in range(0,len(o),BATCH):
                xb,yb=X[o[i:i+BATCH]],y[o[i:i+BATCH]]
                rx,ry=buf.sample(len(xb))
                if rx is not None:xb=np.concatenate([xb,rx]);yb=np.concatenate([yb,ry])
                net.step(net.grad(xb,yb))
        buf.add(X,y)
    return net.acc(Xte,yte),784

def run_hybrid():
    net=ScaledSNN(784,10,capacity=500,seed=seed,lr=5e-3,w_in_gain=5.0);buf=Res(CAP,seed)
    def sacc(X,y,bs=500):
        h=0
        for i in range(0,len(X),bs):
            a,_=net.run(latency_encode(X[i:i+bs],T),onehot(y[i:i+bs],10),dm,learn=False);h+=a*len(X[i:i+bs])
        return h/len(X)
    for c in TASKS:
        X,y=td(c);nf=net.n;net.grow(100,n_frozen=nf)
        for ep in range(EPOCHS):
            o=rng.permutation(len(X))
            for i in range(0,len(o),BATCH):
                xb,yb=X[o[i:i+BATCH]],y[o[i:i+BATCH]]
                rx,ry=buf.sample(len(xb))
                if rx is not None:xb=np.concatenate([xb,rx]);yb=np.concatenate([yb,ry])
                net.run(latency_encode(xb,T),onehot(yb,10),dm,learn=True,n_frozen=nf,loss="ce")
        buf.add(X,y)
    return sacc(Xte,yte),784

def run_lat4():
    net=ScaledSNN(784,10,capacity=500,seed=seed,lr=5e-3,w_in_gain=5.0);net.grow(500)
    buf=QRes(CAP,seed,dim=500,bits=4)
    def sacc(X,y,bs=500):
        h=0
        for i in range(0,len(X),bs):
            a,_=net.run(latency_encode(X[i:i+bs],T),onehot(y[i:i+bs],10),dm,learn=False);h+=a*len(X[i:i+bs])
        return h/len(X)
    for ti,c in enumerate(TASKS):
        X,y=td(c);nf=0 if ti==0 else net.n
        for ep in range(EPOCHS):
            o=rng.permutation(len(X))
            for i in range(0,len(o),BATCH):
                xb,yb=X[o[i:i+BATCH]],y[o[i:i+BATCH]]
                net.run(latency_encode(xb,T),onehot(yb,10),dm,learn=True,n_frozen=nf,loss="ce")
                rf,ry=buf.sample(len(xb))
                if rf is not None:net.head_replay(rf[:,:net.n],onehot(ry,10))
        Xc,yc=X[:1000],y[:1000]
        feats=[net.features(latency_encode(Xc[i:i+500],T),dm) for i in range(0,len(Xc),500)]
        buf.add(np.concatenate(feats),yc,cur_n=net.n)
    return sacc(Xte,yte),500*4//8+2

acc,bps={"mlp":run_mlp,"hybrid":run_hybrid,"lat4":run_lat4}[method]()
tot=CAP*bps
print(f"RESULT method={method} cap={CAP} ACC={acc:.3f} bayt/örnek={bps} toplam_bayt={tot}",flush=True)
json.dump({"method":method,"cap":CAP,"acc":acc,"bps":bps,"bytes":tot},open(f"/tmp/a4_{method}_{CAP}_{seed}.json","w"))
