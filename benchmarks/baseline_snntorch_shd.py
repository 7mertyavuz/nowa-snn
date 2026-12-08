"""
baseline_snntorch_shd.py — B1: isimli DIŞ baseline (snnTorch surrogate-gradient BPTT).

Amaç: NOW-A'in KENDİ arenasında (gerçek SHD, aynı binleme: T=100, 700 kanal, 20 sınıf)
güçlü, yaygın-kullanılan bir tam-BPTT SNN'in DOĞRULUK TAVANINI ölçmek. NOW-A'in ssm2 tabanı
burada 0.774; bu script bağımsız bir referans (snnTorch recurrent-LIF, fast-sigmoid
surrogate, Adam) verir → "NOW-A ne kadar geride/önde?" sorusunu dürüstçe cevaplar.

Bu bir RAKİP değil TAVAN referansıdır: snnTorch tam-BPTT kullanır (bellek T×; NOW-A'in
BPTT'siz yerel-kural iddiasının tam zıddı). Karşılaştırma "aynı doğrulukta mıyız" değil,
"BPTT'siz taban, BPTT tavanına ne kadar yakın" eksenindedir.

Çalıştır (GPU önerilir):
    python baseline_snntorch_shd.py                 # tam SHD, H=256, 40 ep
    python baseline_snntorch_shd.py 512 40 128      # <hidden> <epoch> <batch>
    SNN_SMOKE=1 python baseline_snntorch_shd.py     # hızlı smoke (limit veri, 2 ep)
"""
import os
import sys
import time

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)
import numpy as np
import torch
import torch.nn as nn

import snntorch as snn
from snntorch import surrogate

from shd_data import load_shd

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE = os.environ.get("SNN_SMOKE", "0") == "1"

H = int(sys.argv[1]) if len(sys.argv) > 1 else (128 if SMOKE else 256)
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else (2 if SMOKE else 40)
BATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 128
SEED = 0


class RecurrentSNN(nn.Module):
    """FC-in → recurrent LIF gizli katman → FC-out → LIF çıkış. Çıkış spike'ları
    zamanda toplanır (rate-readout); CE bu logit'ler üstünde. Standart snnTorch
    SHD baseline mimarisi (Zenke/Neftci hattı)."""

    def __init__(self, n_in=700, n_hid=256, n_out=20, beta=0.9, in_scale=1.0):
        super().__init__()
        sg = surrogate.fast_sigmoid(slope=25)
        self.fc_in = nn.Linear(n_in, n_hid)
        self.fc_rec = nn.Linear(n_hid, n_hid, bias=False)   # recurrent bağ
        self.lif1 = snn.Leaky(beta=beta, spike_grad=sg, learn_beta=True)
        self.fc_out = nn.Linear(n_hid, n_out)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=sg, learn_beta=True)
        self.n_hid = n_hid
        # in_scale: YOĞUN event girdisi (DVS) LIF'i doygunlaştırır → girdi akımını ölçekle.
        # SHD (seyrek) için 1.0; DVS (yoğun) için <1 (ör. 0.05) doygunluğu önler.
        self.in_scale = in_scale

    def forward(self, x):                # x: (T, B, n_in)
        T, B, _ = x.shape
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spk1 = torch.zeros(B, self.n_hid, device=x.device)
        out_sum = 0.0
        for t in range(T):
            cur1 = self.in_scale * self.fc_in(x[t]) + self.fc_rec(spk1)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc_out(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            out_sum = out_sum + spk2
        return out_sum                   # (B, n_out) — toplam spike sayısı = logit


def _batches(X, y, bs, shuffle, rng):
    idx = np.arange(len(X))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        # (B,T,C) → (T,B,C)
        xb = torch.from_numpy(X[j]).to(DEV).permute(1, 0, 2).contiguous()
        yb = torch.from_numpy(y[j]).to(DEV)
        yield xb, yb


@torch.no_grad()
def evaluate(model, X, y, bs, rng):
    model.eval()
    correct = 0
    for xb, yb in _batches(X, y, bs, False, rng):
        logits = model(xb)
        correct += (logits.argmax(1) == yb).sum().item()
    return correct / len(X)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    limit = 400 if SMOKE else None
    Xtr, ytr, Xte, yte = load_shd(nb_steps=100, t_max=1.4, limit=limit)
    print(f"snnTorch BPTT baseline | dev={DEV} H={H} ep={EPOCHS} batch={BATCH} "
          f"| train={len(Xtr)} test={len(Xte)} | ssm2 referans=0.774", flush=True)

    model = RecurrentSNN(n_in=700, n_hid=H, n_out=20).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, betas=(0.9, 0.999))
    lossfn = nn.CrossEntropyLoss()

    best = 0.0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for xb, yb in _batches(Xtr, ytr, BATCH, True, rng):
            opt.zero_grad()
            logits = model(xb)
            loss = lossfn(logits, yb)
            loss.backward()
            opt.step()
            tot += loss.item()
        acc = evaluate(model, Xte, yte, BATCH, rng)
        best = max(best, acc)
        print(f"  ep{ep:02d} loss={tot:.2f} test={acc:.4f} best={best:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print("=" * 70)
    print(f"snnTorch BPTT baseline EN İYİ test = {best:.4f}")
    print(f"  karşılaştırma: NOW-A ssm2 (BPTT'siz yerel-taban) 0.774 | "
          f"e-prop 0.30 | rate-MLP 0.50 | şans 0.05")
    delta = 0.774 - best
    if best >= 0.774:
        print(f"  → BPTT tavanı ssm2'yi {best-0.774:+.3f} geçti (beklenen: tam-BPTT "
              f"güçlü); NOW-A BPTT'siz + yerel iken bu tavana yakın.")
    else:
        print(f"  → ssm2 (BPTT'siz) bu BPTT baseline'ı {-delta:+.3f} GEÇİYOR "
              f"(NOW-A lehine güçlü sonuç).")
    print("=" * 70)


if __name__ == "__main__":
    main()
