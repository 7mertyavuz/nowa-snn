"""NOW-A — nowacore (C++) vs Python e-prop: doğruluk + hız kıyası."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # kok cekirdek modulleri

import time, numpy as np
try:
    import nowacore
except ImportError:                       # geriye dönük: eski `auracore` derlemesi de kabul
    try:
        import auracore as nowacore
    except ImportError:
        raise SystemExit(
            "nowacore (C++ çekirdeği) bulunamadı. Önce derleyin (bkz. docs/BUILD_CPP.md):\n"
            "  pip install pybind11\n"
            "  c++ -O3 -std=c++14 -fopenmp -shared -fPIC \\\n"
            "      $(python3 -m pybind11 --includes) \\\n"
            "      nowacore.cpp -o nowacore$(python3-config --extension-suffix)"
        )
from merge import GrowingNet, make_task

A = np.exp(-1/20.0); K = np.exp(-1/20.0); THR=0.6; GAM=0.3

def py_net(n_in, n, n_out, lr, seed):
    net = GrowingNet(n_in, n_out, capacity=n, lr=lr, reg=0.0, target_rate=0.1, seed=seed)
    net.grow(n); return net

def cpp_net(n_in, n, n_out, lr):
    return nowacore.EpropNet(n_in, n, n_out, A, K, THR, GAM, lr, 0.0, 0.1)

print("="*64); print("NOW-A — nowacore (C++) vs Python e-prop"); print("="*64)

# ---------- 1) DOĞRULUK: aynı init -> aynı öğrenme mi? ----------
print("\n[1] Doğruluk: aynı başlangıç ağırlığı, 40 epoch")
n_in,C,n,Tc,M = 24,4,20,40,16
X,tg,dec,_,_ = make_task(M=M,C=C,n_in=n_in,T=Tc,seed=5)
rng=np.random.default_rng(7)
W0 = rng.normal(0,0.2,(n,n_in+n)); 
for j in range(n): W0[j,n_in+j]=0.0
Wo0 = rng.normal(0,0.2,(C,n))

p = py_net(n_in,n,C,5e-3,seed=9)
p.W[:n,:n_in+n]=W0.copy(); p.W_out[:,:n]=Wo0.copy()
c = cpp_net(n_in,n,C,5e-3)
c.set_W(W0.ravel().copy()); c.set_Wout(Wo0.ravel().copy())

for ep in range(40):
    pa,_,_ = p.run(X,tg,dec,learn=True)
    ca = c.run_epoch(X,tg,dec,True)
    if ep%10==0 or ep==39: print(f"  epoch {ep:>3}  python={pa:.3f}  C++={ca:.3f}")
diff=abs(pa-ca)
print(f"  son fark |python-C++| = {diff:.3f}")
# zero-copy teyidi
w=c.get_W(); print(f"  get_W zero-copy view mı (OWNDATA False olmalı): {not w.flags['OWNDATA']}")

# ---------- 2) HIZ: ölçek-duvarı config'leri ----------
Ts=12; dec_s=np.zeros(Ts); dec_s[8:]=1.0
print("\n[2] Hız (ms/epoch, T=12, B=48):")
print(f"  {'girdi':>6} {'nöron':>6} {'python':>9} {'C++':>8} {'hızlanma':>9}")
configs=[(64,40),(64,80),(256,80),(784,80),(784,160)]
res=[]
for n_in,n in configs:
    B=48
    Xs=(np.random.default_rng(0).random((B,Ts,n_in))<0.3).astype(np.float64)
    tgs=np.zeros((B,5)); tgs[np.arange(B),np.arange(B)%5]=1.0
    pn=py_net(n_in,n,5,5e-3,seed=1); cn=cpp_net(n_in,n,5,5e-3)
    pn.run(Xs,tgs,dec_s,learn=True); cn.run_epoch(Xs,tgs,dec_s,True)  # ısınma
    t0=time.perf_counter()
    for _ in range(4): pn.run(Xs,tgs,dec_s,learn=True)
    pm=(time.perf_counter()-t0)/4*1000
    t0=time.perf_counter()
    for _ in range(20): cn.run_epoch(Xs,tgs,dec_s,True)
    cm=(time.perf_counter()-t0)/20*1000
    res.append((n_in,n,pm,cm,pm/cm))
    print(f"  {n_in:>6} {n:>6} {pm:>8.1f} {cm:>7.1f} {pm/cm:>8.0f}x")

avg=np.mean([r[4] for r in res])
print(f"\n  ortalama hızlanma: ~{avg:.0f}x")

print("\nDoğrulama:")
ok1 = diff < 0.12 and pa>0.8 and ca>0.8
print(f"  [{'PASS' if ok1 else 'FAIL'}] C++ ve Python aynı öğreniyor (fark<0.12, ikisi de>0.8)")
ok2 = res[-1][4] > 5
print(f"  [{'PASS' if ok2 else 'FAIL'}] C++ belirgin hızlı (en büyük config >5x)")
ok3 = not w.flags['OWNDATA']
print(f"  [{'PASS' if ok3 else 'FAIL'}] Ağırlıklar zero-copy view ile veriliyor")
assert ok1 and ok2 and ok3, "C++ çekirdek kapısı geçilemedi"

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import figstyle; figstyle.apply_style()
    from figstyle import FIXED, GOOD, NOWA
    labels=[f"{a}g/{b}n" for a,b,_,_,_ in res]
    pm=[r[2] for r in res]; cm=[r[3] for r in res]; sp=[r[4] for r in res]
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    x=np.arange(len(res)); w_=0.38
    ax[0].bar(x-w_/2,pm,w_,color=FIXED,label="Python (numpy)")
    ax[0].bar(x+w_/2,cm,w_,color=NOWA,label="nowacore (C++)")
    ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(labels,fontsize=8)
    ax[0].set_ylabel("ms/epoch (log)"); ax[0].set_title("e-prop adım süresi"); ax[0].legend(fontsize=8)
    ax[1].bar(x,sp,color=GOOD); ax[1].set_xticks(x); ax[1].set_xticklabels(labels,fontsize=8)
    ax[1].set_ylabel("hızlanma (x)"); ax[1].set_title(f"C++ hızlanması (ort ~{avg:.0f}x)")
    for i,s in enumerate(sp): ax[1].text(i,s,f"{s:.0f}x",ha="center",va="bottom",fontsize=8)
    plt.tight_layout(); plt.savefig("cpp_speedup.png",dpi=110); print("\n  grafik: cpp_speedup.png")
except Exception as e: print("  (grafik atlandı:",e,")")

print("\n"+"="*64)
print("C++ ÇEKİRDEK ✓ — aynı e-prop, saf C++'ta, zero-copy; ölçek duvarı yıkıldı")
print("="*64)
