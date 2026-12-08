"""F1.1 — Avalanche ile BAĞIMSIZ doğrulama adaptörü.

✅ DURUM: **KOŞULDU (2026-07-25).** Split-MNIST class-IL, 5 deneyim × 2 sınıf,
tek head, test'te görev etiketi yok. Avalanche 0.6.0'ın KENDİ benchmark'ı ve
KENDİ metrikleri. Ham log: `benchmarks/avalanche_splitmnist.log`.

    | yöntem              | model   | final ACC | forgetting |
    |---------------------|---------|-----------|------------|
    | GEM                 | MLP-256 | 0.9205    | 0.0822     |
    | Replay (ER)         | MLP-256 | 0.9009    | 0.1055     |
    | DER++               | MLP-256 | 0.8993    | 0.0993     |
    | **NOW-A**           | SNN-500 | **0.8184**| 0.1814     |
    | LwF                 | MLP-256 | 0.1971    | 0.9942     |
    | Naive (kontrol)     | MLP-256 | 0.1967    | 0.9939     |
    | EWC                 | MLP-256 | 0.1967    | 0.9942     |

Okuma: NOW-A **replay-tabanlı bandın içinde** (0.82), salt-düzenlileştirme
yöntemlerinin (EWC/LwF, ~0.20 — class-IL'de çöküyorlar, literatürde bilinen
sonuç) çok üstünde, GEM/ER/DER++'ın (0.90–0.92) altında. Kendi harness'ımızın
0.771–0.789 aralığıyla tutarlı. **Kaybettik ve yayınlıyoruz.**

Tekrar üretmek için:
    pip install -r requirements-avalanche.txt
    cd benchmarks && python avalanche_adapter.py --selftest   # önce bu
    cd benchmarks && python avalanche_adapter.py --epochs 3

`--selftest` kasıtlı olarak vardır: adaptör koşulmadan doğru varsayılmamalı.

────────────────────────────────────────────────────────────────────────────────
NEDEN BU TASARIM (ve neden NOW-A bir `model` değil, bir `strategy`)
────────────────────────────────────────────────────────────────────────────────
İlk akla gelen "NOW-A'i bir `torch.nn.Module` yapıp Avalanche stratejilerine ver"
yaklaşımı **çalışmaz** ve nedeni önemlidir: EWC/LwF/GEM/DER++ hepsi modelin
üzerinden **torch autograd gradyanı** akıtır. NOW-A ise gradyanını kendi YEREL
kuralıyla (iki-geçişli e-prop, saf NumPy) hesaplar — autograd grafiği yoktur.
Onu bir `model` gibi takmak ya sessizce yanlış gradyan üretir ya da çöker.

Doğru sınır şudur:
  * Avalanche'tan alınan: **benchmark** (Split-MNIST/CIFAR-10 class-IL, onların
    böl-dağıt protokolü) ve **değerlendirme** (onların metrikleri: stream accuracy,
    experience accuracy, forgetting).
  * NOW-A'in kendisi: bir `SupervisedTemplate` alt sınıfı olarak sarılır ve
    `training_epoch` / `eval_epoch` override edilir → öğrenme NOW-A'in kendi
    kuralıyla yapılır, çekirdek kod DEĞİŞMEZ.
  * Baseline'lar (EWC, LwF, GEM, Replay, DER++): standart bir torch MLP üstünde,
    Avalanche'ın kendi implementasyonlarıyla.

Bu, "aynı benchmark + aynı metrik, farklı öğrenici" karşılaştırmasıdır — hakemin
istediği şey budur. "Aynı model, farklı strateji" DEĞİLDİR ve bu fark raporda
açıkça yazılmalıdır: NOW-A'in mimarisi de baseline'lardan farklıdır, dolayısıyla
tablo bir *sistem* karşılaştırmasıdır, izole bir *strateji* karşılaştırması değil.

DÜRÜSTLÜK NOTU: bu doğrulamanın amacı kazanmak değil. `docs/EVIDENCE.md` zaten
Split-MNIST class-IL'de MLP+ER'nin (0.889) NOW-A'in (0.789) üstünde olduğunu
yazıyor. Beklenti NOW-A'in Avalanche baseline'larının altında kalmasıdır;
**kaybetsek de yayınlanır** — yol haritası F1.1 bunu açıkça söylüyor.
"""
import argparse
import os
import sys
import time

import _console_utf8  # noqa: F401  (Avalanche'ın tqdm çubuğu ▏ basıyor → cp1254 çöker)
import numpy as np


# NOT — eksik paketleri `sys.modules` şimiyle sahte modüllerle doldurmak
# denendi ve KASITLI OLARAK TERK EDİLDİ: `topk_acc` gerçek `torchmetrics`i hesap
# için kullanıyor, yani şimli bir koşum sessizce YANLIŞ metrik üretebilirdi.
# Bağımsız doğrulamanın tüm amacı metriklerin bizim olmaması olduğuna göre,
# metrik hattını sahtelemek bu görevi anlamsız kılardı. O yüzden eksik bağımlılıkta
# şim değil, DUR ve söyle.
def _require_avalanche():
    """Avalanche'ı ŞİMSİZ import et; eksikse ne yapılacağını söyleyip çık."""
    try:
        import avalanche  # noqa: F401
    except ModuleNotFoundError as e:
        print("=" * 74)
        print("BLOKE: Avalanche import edilemiyor — eksik bağımlılık:", e.name)
        print("=" * 74)
        print("avalanche-lib kurulu olabilir ama modül düzeyinde import ettiği")
        print("torchmetrics / wandb / GPUtil paketleri eksik olduğunda import çöküyor.")
        print("\nAçmak için:\n    pip install -r requirements-avalanche.txt\n")
        print("Şimlerle ZORLAMAYIN: topk_acc gerçek torchmetrics'i hesap için")
        print("kullanır; şimli koşum sessizce yanlış metrik üretebilir.")
        print("=" * 74)
        sys.exit(2)


# ---------------------------------------------------------------------------
# NOW-A → Avalanche SupervisedTemplate sarmalayıcısı
# ---------------------------------------------------------------------------
def build_nowa_strategy(n_in, n_classes, evaluator, capacity=500, epochs=3,
                        lr=5e-3, seed=0, grow_block=100, buf_cap=500,
                        w_in_gain=5.0, replay_lr_scale=0.2):
    """⚠ HİPERPARAMETRELER KEYFİ DEĞİL — `run_split_mnist.run_snn_hybrid`'in
    doğrulanmış "A2/latent" reçetesinin BİREBİR aynısıdır (capacity=500,
    lr=5e-3, w_in_gain=5.0, grow=100/görev, BUF_CAP=500, EPOCHS=3,
    replay_lr_scale=0.2, dec_mask T//2). Sapmak, Avalanche tablosunu NOW-A'in
    değil ADAPTÖRÜN hatasını ölçer hale getirir — ilk denemede tam olarak bu oldu:
    varsayılan w_in_gain=1.0 ve replay'in aynı batch'te n_frozen ile koşulması
    yüzünden NOW-A 0.181'e (forgetting 0.97) çöktü, yani kendi harness'ımızın
    0.771'iyle çelişti. Bu bir NOW-A sonucu değil, adaptör bug'ıydı.

    NOW-A'i Avalanche stratejisi olarak sarmalar; ÇEKİRDEK KOD DEĞİŞMEZ.
    `SupervisedTemplate`'in eğitim döngüsü override edilir: veri Avalanche'ın
    dataloader'ından gelir, NumPy'a çevrilir ve `ScaledSNN.run(learn=True)` ile
    NOW-A'in kendi yerel kuralıyla öğrenilir. Değerlendirme Avalanche'ın metrik
    hattından geçer.
    """
    import torch
    from avalanche.training.templates import SupervisedTemplate

    from snn_scaled import ScaledSNN, onehot

    class NOWAStrategy(SupervisedTemplate):
        """Avalanche stratejisi; içi saf-NumPy NOW-A."""

        def __init__(self):
            # SupervisedTemplate bir model/optimizer bekler; NOW-A autograd
            # kullanmadığı için kukla (hiç adım atılmayan) bir tanesi verilir.
            dummy = torch.nn.Linear(1, 1)
            super().__init__(model=dummy,
                             optimizer=torch.optim.SGD(dummy.parameters(), lr=0.0),
                             train_mb_size=100, train_epochs=epochs,
                             eval_mb_size=500, evaluator=evaluator)
            self.net = ScaledSNN(n_in, n_classes, capacity=capacity, seed=seed,
                                 lr=lr, w_in_gain=w_in_gain)
            self.dec_mask = np.zeros(T_STEPS, dtype=np.float32)
            self.dec_mask[T_STEPS // 2:] = 1.0
            # Tampon HAM piksel tutar (reçetedeki gibi), kodlanmış spike değil:
            # 784 float vs 20×784 — hem bellek hem "replay ne saklıyor" dürüstlüğü.
            self.buf_X, self.buf_y = [], []
            self.buf_seen = 0
            self.rng = np.random.default_rng(seed)
            self.total_budget = 0          # engineering methodology contract: bütçe SAYILIR ve raporlanır
            self._pending = []             # görev sonunda tampona eklenecek ham veri

        # --- yardımcılar ---------------------------------------------------
        def _flat(self, x):
            return x.detach().cpu().numpy().reshape(len(x), -1).astype(np.float32)

        def _encode(self, flat):
            from snn_scaled import latency_encode
            return latency_encode(flat, T_STEPS)

        def _replay_sample(self, k):
            if not self.buf_X:
                return None, None
            idx = self.rng.integers(0, len(self.buf_X), k)
            return (np.stack([self.buf_X[i] for i in idx]),
                    np.array([self.buf_y[i] for i in idx]))

        def _reservoir_add(self, X, y):
            """Reservoir sampling — reçetedeki `Reservoir.add` ile aynı davranış.
            Görev SONUNDA çağrılır (görev içinde değil), yoksa replay o anki
            görevin verisiyle dolar ve eski görevleri koruma işlevi kaybolur."""
            for i in range(len(X)):
                self.buf_seen += 1
                if len(self.buf_X) < buf_cap:
                    self.buf_X.append(X[i]); self.buf_y.append(int(y[i]))
                else:
                    j = int(self.rng.integers(0, self.buf_seen))
                    if j < buf_cap:
                        self.buf_X[j] = X[i]; self.buf_y[j] = int(y[i])

        # --- Avalanche kancaları -------------------------------------------
        # NOT: `training_epoch`/`eval_epoch` gövdeleri SupervisedTemplate'inkiyle
        # aynı kanca sırasını korur (_unpack_minibatch → _before_* → ... →
        # _after_*), yalnız forward/backward/optimizer bloğu NOW-A'in yerel
        # kuralıyla değiştirilir. Kanca sırası korunmazsa Avalanche'ın metrik
        # hattı (accuracy/forgetting) sessizce yanlış toplar.
        def _nowa_logits(self, pred):
            """NOW-A'in sınıf tahminini metrik hattının beklediği logit tensörüne
            çevir. Argmax korunur; accuracy/forgetting metrikleri argmax'a bakar."""
            out = torch.zeros(len(pred), n_classes, device=self.device)
            out[torch.arange(len(pred)), torch.as_tensor(np.asarray(pred))] = 1.0
            return out

        def training_epoch(self, **kwargs):
            """NOW-A'in kendi yerel kuralıyla bir epoch. Autograd YOK.

            İKİ AYRI ÖĞRENME ADIMI (reçetenin "A2" yolu — kritik):
              1. YENİ veri, `n_frozen=nf` ile → görev-içi yapısal izolasyon korunur.
              2. REPLAY, AYRI çağrıda `n_frozen=0` ve düşük lr ile → donmuş eski
                 devre de tazelenebilir.
            Replay'i (1)'in batch'ine karıştırmak — ilk denememde yaptığım şey —
            replay gradyanını da dondurur, eski bölgeler onarılamaz ve class-IL
            çöker (ölçüldü: 0.181, forgetting 0.97).
            """
            nf = self._nf_at_task_start
            for self.mbatch in self.dataloader:
                if self._stop_training:
                    break
                self._unpack_minibatch()
                self._before_training_iteration(**kwargs)
                self.loss = self._make_empty_loss()

                flat = self._flat(self.mb_x)
                yb = self.mb_y.detach().cpu().numpy()

                self._before_forward(**kwargs)
                # (1) yeni veri — korumalı
                _acc, pred = self.net.run(self._encode(flat),
                                          onehot(yb, n_classes), self.dec_mask,
                                          learn=True, n_frozen=nf, loss="ce")
                self.mb_output = self._nowa_logits(pred)
                self._after_forward(**kwargs)
                self.total_budget += len(flat)

                # (2) replay — ayrı adım, donmuş devreye de akar, nazik lr
                rx, ry = self._replay_sample(len(flat))
                if rx is not None:
                    base = self.net.lr
                    self.net.lr = base * replay_lr_scale
                    self.net.run(self._encode(rx), onehot(ry, n_classes),
                                 self.dec_mask, learn=True, n_frozen=0, loss="ce")
                    self.net.lr = base
                    self.total_budget += len(rx)

                self._pending.append((flat, yb))
                self._after_training_iteration(**kwargs)

        def _before_training_exp(self, **kwargs):
            """Yeni görev: nörogenez (görev başına sabit blok) + donma sınırı.
            Reçetedeki `n_frozen = net.n; net.grow(100, n_frozen=n_frozen)`."""
            self._nf_at_task_start = self.net.n
            self.net.grow(grow_block, n_frozen=self._nf_at_task_start)
            self._pending = []
            super()._before_training_exp(**kwargs)

        def _after_training_exp(self, **kwargs):
            """Görev SONUNDA tamponu güncelle (görev içinde değil — reçetedeki
            `buf.add(X, y)` konumu)."""
            if self._pending:
                X = np.concatenate([p[0] for p in self._pending])
                y = np.concatenate([p[1] for p in self._pending])
                self._reservoir_add(X, y)
                self._pending = []
            super()._after_training_exp(**kwargs)

        def eval_epoch(self, **kwargs):
            """Değerlendirme: öğrenme YOK, metrikler Avalanche hattından geçer."""
            for self.mbatch in self.dataloader:
                self._unpack_minibatch()
                self._before_eval_iteration(**kwargs)

                self._before_eval_forward(**kwargs)
                yb = self.mb_y.detach().cpu().numpy()
                _acc, pred = self.net.run(self._encode(self._flat(self.mb_x)),
                                          onehot(yb, n_classes),
                                          self.dec_mask, learn=False)
                self.mb_output = self._nowa_logits(pred)
                self._after_eval_forward(**kwargs)
                self.loss = self._make_empty_loss()

                self._after_eval_iteration(**kwargs)

    return NOWAStrategy()


T_STEPS = 20          # spike kodlama zaman adımı (energy.py ile aynı)


def selftest():
    """Adaptörün koşulabilir olduğunu doğrula (sayı üretmez).

    Bu, 'yazdım demek koştu demek değildir' kuralının somut hâli: tablo
    üretilmeden önce bu geçmeli."""
    _require_avalanche()
    from avalanche.benchmarks.classic import SplitMNIST
    from avalanche.evaluation.metrics import accuracy_metrics, forgetting_metrics
    from avalanche.logging import InteractiveLogger
    from avalanche.training.plugins import EvaluationPlugin

    bench = SplitMNIST(n_experiences=5, return_task_id=False, seed=0)
    ev = EvaluationPlugin(accuracy_metrics(stream=True, experience=True),
                          forgetting_metrics(stream=True),
                          loggers=[InteractiveLogger()])
    strat = build_nowa_strategy(784, 10, ev, capacity=500, epochs=1)
    exp = bench.train_stream[0]
    strat.train(exp)
    res = strat.eval(bench.test_stream[:1])
    print("\nSELFTEST OK — adaptör koşuyor. Bütçe (learn=True örnek):",
          strat.total_budget)
    print("İlk deneyim metrikleri:", {k: round(v, 4) for k, v in res.items()
                                      if "Top1_Acc" in k})


def _fresh_eval():
    from avalanche.evaluation.metrics import accuracy_metrics, forgetting_metrics
    from avalanche.logging import TextLogger
    from avalanche.training.plugins import EvaluationPlugin
    devnull = open(os.devnull, "w", encoding="utf-8")
    return EvaluationPlugin(
        accuracy_metrics(stream=True, experience=True),
        forgetting_metrics(stream=True),
        loggers=[TextLogger(devnull)])


def _run_stream(strategy, bench, label, t0):
    """Avalanche'ın KENDİ eğitim/değerlendirme akışı. Her deneyimden sonra TÜM
    test stream'i değerlendirilir → forgetting doğru hesaplanır."""
    res = {}
    for i, exp in enumerate(bench.train_stream):
        strategy.train(exp)
        res = strategy.eval(bench.test_stream)
        print(f"    {label}: exp{i} bitti ({time.time()-t0:.0f}s)", flush=True)
    return res


def _pick(res, needle):
    for k, v in res.items():
        if needle in k:
            return float(v)
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    _require_avalanche()
    import torch
    from avalanche.benchmarks.classic import SplitMNIST
    from avalanche.models import SimpleMLP
    from avalanche.training.supervised import (DER, EWC, GEM, LwF, Naive,
                                               Replay)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 78)
    print("F1.1 — Avalanche Split-MNIST class-IL (BAĞIMSIZ protokol + metrikler)")
    print("=" * 78)
    print(f"avalanche 0.6.0 | 5 deneyim × 2 sınıf | tek head, görev etiketi YOK "
          f"(class-IL) | epochs={args.epochs} | seed={args.seed} | device={dev}")
    print("Benchmark ve metrikler Avalanche'ın; öğreniciler bizim + onların.\n")

    t0 = time.time()
    rows = []

    # --- baseline'lar: standart torch MLP üstünde, Avalanche stratejileriyle ---
    def mlp_and_opt():
        m = SimpleMLP(num_classes=10, input_size=784, hidden_size=256)
        return m, torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)

    crit = torch.nn.CrossEntropyLoss()
    common = dict(train_mb_size=100, train_epochs=args.epochs, eval_mb_size=500,
                  device=dev)

    baselines = [
        ("Naive (kontrol)", lambda m, o, e: Naive(m, o, crit, evaluator=e, **common)),
        ("EWC", lambda m, o, e: EWC(m, o, crit, ewc_lambda=0.4, evaluator=e, **common)),
        ("LwF", lambda m, o, e: LwF(m, o, crit, alpha=1.0, temperature=2.0,
                                    evaluator=e, **common)),
        ("GEM", lambda m, o, e: GEM(m, o, crit, patterns_per_exp=256,
                                    evaluator=e, **common)),
        ("Replay (ER)", lambda m, o, e: Replay(m, o, crit, mem_size=400,
                                               evaluator=e, **common)),
        ("DER++", lambda m, o, e: DER(m, o, crit, mem_size=400, alpha=0.1,
                                      beta=0.5, evaluator=e, **common)),
    ]

    for label, build in baselines:
        torch.manual_seed(args.seed)
        bench = SplitMNIST(n_experiences=5, return_task_id=False, seed=args.seed)
        m, o = mlp_and_opt()
        strat = build(m, o, _fresh_eval())
        res = _run_stream(strat, bench, label, t0)
        rows.append((label, _pick(res, "Top1_Acc_Stream"),
                     _pick(res, "StreamForgetting"), "MLP-256", "—"))
        print(f"  {label:<16} final stream ACC={rows[-1][1]:.4f} "
              f"forgetting={rows[-1][2]:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # --- NOW-A: kendi yerel kuralı, aynı benchmark + aynı metrikler -----------
    torch.manual_seed(args.seed)
    bench = SplitMNIST(n_experiences=5, return_task_id=False, seed=args.seed)
    nowa = build_nowa_strategy(784, 10, _fresh_eval(), capacity=500,
                               epochs=args.epochs, seed=args.seed)
    res = _run_stream(nowa, bench, "NOW-A", t0)
    rows.append(("NOW-A (self-sizing)", _pick(res, "Top1_Acc_Stream"),
                 _pick(res, "StreamForgetting"), f"SNN-{nowa.net.n}",
                 f"{nowa.total_budget}"))
    print(f"  {'NOW-A':<16} final stream ACC={rows[-1][1]:.4f} "
          f"forgetting={rows[-1][2]:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # --- tablo ---------------------------------------------------------------
    print("\n" + "-" * 78)
    print(f"{'yöntem':<22}{'model':>12}{'final ACC':>12}{'forgetting':>13}"
          f"{'bütçe':>12}")
    print("-" * 78)
    for label, acc, forg, model, bud in sorted(rows, key=lambda r: -r[1]):
        print(f"{label:<22}{model:>12}{acc:>12.4f}{forg:>13.4f}{bud:>12}")
    print("-" * 78)
    print("Metrikler Avalanche'ın: Top1_Acc_Stream (tüm test stream'i, son deneyim")
    print("sonrası) ve StreamForgetting. Protokol class-IL: tek head, test'te görev")
    print("etiketi YOK — literatürün zor saydığı ayar.\n")
    print("DÜRÜST OKUMA:")
    print("  * Bu bir SİSTEM karşılaştırmasıdır, izole bir strateji karşılaştırması")
    print("    DEĞİL: baseline'lar MLP-256 üstünde torch autograd ile öğrenir,")
    print("    NOW-A spiking + yerel e-prop kullanır. Mimari de farklıdır.")
    print("  * Bütçe sütunu yalnız NOW-A için raporlanabiliyor (kendi muhasebemiz).")
    print("    Avalanche stratejilerinin replay örnekleri bu sayaçtan geçmiyor —")
    print("    yani bütçe-eşleşmesi bu tabloda GARANTİ EDİLMİŞ DEĞİLDİR ve tablo")
    print("    bu haliyle bir üstünlük iddiasına dayanak yapılamaz.")
    print("  * Amaç kazanmak değil: 'kendi harness'ınızda ölçmüşsünüz' itirazını")
    print("    kapatmak. Kaybetsek de yayınlanır (yol haritası F1.1).")
    print("=" * 78)


if __name__ == "__main__":
    main()
