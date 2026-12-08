# REPRODUCE_ALL — her manşet sayı: komut · log · commit

*28 Temmuz 2026 · S8 · Bu dosyanın işi tek başına yeterli olmaktır: bir hakem burayı
açıp, başka hiçbir dosyaya bakmadan, dosyadaki **her** manşet sayıyı koşabilmeli ve
o sayının hangi commit'te üretildiğini görebilmeli.*

`archived project briefsreproduce.md` ticari dosyanın manşetlerini kapsar; **bu dosya bilimsel
iddiaların tamamını** kapsar ve geri çekilenleri de listeler.

---

## 0 · Ortam ve kapılar

```bash
# Bağımlılık: yalnız NumPy (+ matplotlib figürler, scikit-learn tek baseline).
# PyTorch YOK. GPU yolu opsiyonel (CuPy). Windows'ta konsol cp1254 → guard otomatik.
pip install -r requirements.txt
export PYTHONIOENCODING=utf-8            # PowerShell: $env:PYTHONIOENCODING="utf-8"

# CI kapılarının tamamı — herhangi bir sayıyı tartışmadan ÖNCE bunlar yeşil olmalı
python -W error::SyntaxWarning -m compileall -q benchmarks demos docs tests .
ruff check .
python -m pytest tests/ -q                      # 157 test
python nowa_env.py                              # env köprüsü self-test
python core.py                                  # omurga self-test (5 kapı)
cd benchmarks && python tests_equiv.py          # two-pass e-prop özdeşliği (1.4e-16)
cd benchmarks && python test_locality_certificate.py
cd benchmarks && python test_grow_er_isolation.py
python continual.py                             # grow-protect kapısı
```

⚠ **GPU koşumları için:** `--dvs-dir` verilmezse script ~2 GB indirmeye başlar.
`data/DVSGesture/*.tar.gz` placeholder'ları **0 byte**'tır. Blackwell (`sm_120`)
için CUDA 12.8+ ve `pip install cupy-cuda13x[ctk]` gerekir.

⚠ **Tüm DVS komutları `benchmarks/` içinden koşulur** (`cd benchmarks`).
`Tee-Object` **kullanma** (PowerShell 5.1 UTF-16LE yazar) — `--out X.log` kullan.

---

## 1 · Ayakta duran manşet sayılar

| # | İddia ve sayı | Komut | Log | Commit |
|---|---|---|---|---|
| **A1** | **Kademeli takvim doğruluğu taşır:** adaptive − `fixed_large` = **+0.040** CI [+0.019, +0.059], p = 0.0016, 20/24, LOO temiz; 166 vs 320 etkin nöron. n = 24 (keşif 0–11 + bağımsız doğrulama 12–23) | `cd benchmarks && bash run_o2_confirm.sh` | `o2c_report.log` | `f374b68` (⚠ *ön-kayıtlı* **denemez**: hipotez dosyası sonuçlarla aynı commit'te — bkz. `7ffc74d`) |
| **A2** | **Budama kriteri önemli:** `act − magk` = **+0.120** CI [+0.089, +0.153], p < 0.0001, 23/24, LOO temiz. Keşif +0.109, bağımsız doğrulama **+0.132**. ⚠ Tek **blok noktasında** işaret güvenilir değil → asıl ifade **blok-ortalamalı** `+0.104` CI [+0.083, +0.124], **24/24 tohum** (T3) | `cd benchmarks && bash run_r2_prune_crit.sh` sonra `bash run_r2b_confirm.sh` | `r2_report.log`, `r2b_newseeds.log`, `r2b_spec.log` | ön-kayıt `35f3686`/`b435e8f` → sonuç `edc49e2`/`3988659`/`b8b6af2` |
| **A2b** | **Blok ekseninde tam tarama (n = 24):** blok-ortalamalı **+0.104** CI [+0.083, +0.124], **24/24**, LOO temiz · eşleşmiş yayılım **0.199** > etki · **iptal oranı 0.77× iki yarıda da** · hücre düzeyi **103/120 (%86)** | `cd benchmarks && python run_s2_criterion_sens.py 0 … 11 … --json s2_criterion_sens.jsonl` ve `… 12 … 23 --ref act=r2b_act_new.jsonl,magk=r2b_magk_new.jsonl --json s2_validation.jsonl`, sonra `cat s2_criterion_sens.jsonl s2_validation.jsonl > s2_combined.jsonl && python run_s2_criterion_sens.py --aggregate s2_combined.jsonl` | `s2_criterion_sens.log`, `s2_validation.log`, `s2_combined.log` | ön-kayıt `77cd9bf` → S2, T3 |
| **A3** | **Kriterler korele ama özdeş değil:** boy-eşleşmeli örtüşme **%69,9** (rastgele %51,1 → **κ = 0.39**) — bu bir SAYIMdır, arena çözünürlüğünden bağımsız | (A2 ile aynı koşum) | `r2_report.log` | `edc49e2` |
| **A4** | **Arama maliyeti:** adaptive − `fixed_discovered` = **−0.075** CI [−0.115, −0.035], p = 0.0068, LOO temiz. **Her iki protokolde de dayanıklı** (blok-ortalamalı −0.073, p = 0.0024) | `cd benchmarks && python run_moat_multiseed.py 0 1 2 3 4 5 6 7 8 9 10 11 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match --json k1_pool_12seed.jsonl` | `k1_pool_12seed.log`, `m2_block_avg.log` | `ded95b6` (L3), `2d063a2` (M2) |
| **A5** | **Ölçüm çözünürlüğü:** σ_konfig **0.0609** vs σ_tohum **0.0355** (**1.71×**); tohum-içi yayılım medyanı **0.123**, aralık 0.064…0.284, **0/12** tohum ≤ 0.05. `fixed_discovered` kolunda 0.0463/0.0221 (2.09×) | `cd benchmarks && python run_block_sensitivity.py 0 1 2 3 4 5 6 7 8 9 10 11 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match --json block_sens.jsonl` (+ `--arm discovered`) | `block_sens.log`, `block_sens_disc.log` | `db86a3e` (M1) |
| **A6** | **Parametre verimliliği (C3, sentetik arena):** **0.934 ± 0.042 @ ~193 etkin nöron**; 300 ve 600 nöronlu sabit ağlarla eşleşmiş CI 0'ı içeriyor; yetersiz provizyon (48) **0.598** | `cd benchmarks && python run_openended.py 0 1 2 3 4 5` | `results_c3_openended_6seed.jsonl` | `a012cec` civarı (F0) |
| **A7** | **Enerji:** FP32 dense MLP'ye karşı **14.0×**; int8/int8 **21.0×**; ⚠ **iso-accuracy'de (h=32) 1.12×**; bellek dahil **0.53–0.66×**; apoptoz **%50↓**; TTFS **5.9×** | `cd benchmarks && python energy.py` | `energy_full.log` | F0 (`0.3`) |
| **A8** | **Bağımsız doğrulama (Avalanche 0.6.0, Split-MNIST class-IL, onların metrikleri):** NOW-A **0.818** · GEM 0.921 · ER 0.901 · DER++ 0.899 · EWC/LwF 0.197 | `pip install -r requirements-avalanche.txt` sonra `cd benchmarks && python avalanche_adapter.py` | `avalanche_splitmnist.log` | `c750216` |
| **A9** | **Yayınlanmış protokole eşitlenme (SHD, Cramer 2020):** onların RSNN tabanı 0.714, biz **0.756**. ⚠ Best-effort RSNN 0.832 ve LSTM 0.857 **üstümüzde** | `cd benchmarks && python shd_published_protocol.py` | `shd_protocol.log` | `8d5f5fb` |
| **A10** | **Yerellik:** feedback alignment bedeli 7.08× → **sign-symmetric 1.42×**, eşleşmiş CI [−0.0001, +0.0234] **0'ı kapsıyor** (6 ayrık tohum) → sinaps başına **1 bit** yetiyor | `python eprop.py --ablation` · `cd benchmarks && python feedback_alignment_sweep.py` | `fa_sweep.log` | `53ad864` |
| **A11** | **Ablation (bütçe-eşleşmeli, 6 tohum, yayılım 1.000×):** replay **+0.785** > apoptoz **+0.090** > nörogenez −0.028 ≈ donma −0.073 | `cd benchmarks && python ablation_budget.py 0 1 2 3 4 5` | `ablation_budget.log` | `d4bf50f` |
| **A12** | **C++ çekirdek:** Python ile **fark 0.000**, **~7–9×** hız | `python demos/cpp_bench.py` | — | — |
| **A13** | **C1 ayırt edici görev:** `flat_linear` **0.271** (şans 0.250) · `flat_mlp` **1.000** · SNN **1.000** ⚠ *"spiking gerekli"* **demiyor** | `cd benchmarks && python run_temporal_bind.py 0 1 2` | `bind_full.log` | `27b5fad` |

---

## 2 · Negatif sonuçlar — bunlar da tek komutla koşulur

Bu bölüm **silinemez** (`engineering methodology contract` dürüstlük sözleşmesi md. 1).

| # | Negatif sonuç | Komut | Log | Commit |
|---|---|---|---|---|
| **N1** | **Arama kararının ölçülebilir değeri YOK:** Δ(`s4` − sabit kör takvim) = **+0.005** CI [−0.038, +0.052], p = 0.9097, 6/12, LOO-dayanıklı. **Ön-kayıtlı** (artefakt ÖNCE ve AYRI commitlendi) | `cd benchmarks && bash run_p2_blind.sh` | `p2_report.log` | ön-kayıt **`bc865e9`** → sonuç **`a2ceb2f`** |
| **N2** | **Karar bedava:** kör takvime `s4`'ün bulduğu kapasite verilince koşum `s4`'ü **12/12 tohumda birebir** üretti (ACC, blok, etkin nöron, döngü bütçesi) → "arama payı" metriği kararın değil **eğitim geçişlerinin** maliyetini ölçüyor | `cd benchmarks && python run_p2_report.py --derive-from o2c_s4_new.jsonl` | `p2_report.log` | `a2ceb2f` |
| **N3** | **Takvimin şekli ölçülemiyor:** üniform 70×5 vs 80,112,64,48,48 → **+0.002 null** (kademeli-kör protokol) ⚠ ama tek-hamlede-aç protokolünde +0.065 (n=24) → **protokole bağlı** | `cd benchmarks && bash run_p2b_uniform.sh` | `p2b_report.log` | ön-kayıt `01a03b3` → sonuç `353bce7` |
| **N4** | **Karıştırma bedava:** aynı blok çok-kümesi **yanlış** görevlere → +0.008 (n=6) / **−0.011** (n=12), ikisi de null → *"talep-güdümlü eşleşme"* **desteklenmiyor** | `cd benchmarks && python run_alloc_control.py` | `fb_alloc_control.log`, `o2_s4_alloc_control.log` | `84da898` (J1b), `e9a5b20` (O2b) |
| **N5** | **Budamamak en iyisi:** `no_prune` **0.442** @352 > `act` 0.397 @172 > `magk` 0.289 @171 → budama, doğruluk için değil **parametre verimliliği** için ödenen bedel | (A2 ile aynı koşum, `mag` kolu `no_prune`'a dejenere olur) | `r2_report.log` | `edc49e2` |
| **N6** | **Arama payı ↓ ≠ boşluk kapanır:** 5 takvim × 12 tohum; pay %69,8 → %2,6 ama boşluk −0.075 / −0.051 / −0.020 / **−0.113** / −0.036 / **+0.024** — **monoton değil** | `cd benchmarks && bash run_o2_all.sh` | `o2_report.log` | `dcf57da` |
| **N7** | **H1b'nin 3-pass düzeltmesi ölçülebilir kazanç vermiyor:** Δ(yumuşatılmış ardışık-fark std) = **+0.002** CI [−0.010, +0.014] null, n = 120 çift. Yeni koşum **gerekmedi** (sıfır GPU) | `cd benchmarks && python p1_signal_std.py --out p1_signal.log` | `p1_signal.log` | `d2fa6d3` |
| **N8** | **Amortisman işe yaramıyor:** arama bedava olan `s3_s1`'de bile adaptive 0.356 < `fixed_discovered` 0.392 | `cd benchmarks && bash run_o2_all.sh` | `o2_report.log` | `96027b1` (O4) |
| **N9** | **"Son göreve az nöron aç" hipotezi elendi:** Δ = +0.047 CI [−0.039, +0.143] null | `cd benchmarks && python run_tail_control.py` | `k3_tail_control.log` | `9236eb7` |
| **N10** | **Tek-tohum çöküşü BUG DEĞİL:** ±2 nöronluk pertürbasyon 0.155'i **0.439** yapıyor (tohum 4, `fixed_prune`); yayılım 0.284 | `cd benchmarks && python run_l2_seed4_probe.py --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000` | `l2_seed4_probe.log` | `f1c31e6` |
| **N11** | **Donma (grow-freeze) doğruluğa yardım etmiyor, replay'siz rejimde ZARARLI:** −0.062 CI [−0.097, −0.028] (0 dışı) | `cd benchmarks && python ablation_2x2.py 0 1 2 3 4 5` | `ablation_2x2.log` | `7373c34` |

---

## 3 · Geri çekilen ve daraltılan iddialar — komutuyla birlikte

Geri çekmenin kendisi bir ölçümdür ve tekrarlanabilir olmalıdır. Makine-okunur
kayıt: `docs/RETRACTIONS.json`; kalıntı kapısı `tests/test_retraction_residue.py`;
sayım kapısı `tests/test_count_consistency.py`.

**Sayım sözleşmesi (T1).** Üç ayrı şey sayılıyor ve **birbirinden türetilemezler**:

| Terim | Sayı | Ne demek | Kanonik kaynak |
|---|---|---|---|
| **geri çekme** | **12** | iddia yanlıştı, geri alındı | `RETRACTIONS.json`, `kategori: geri_cekme` |
| **daraltma** | **4** | iddia ayakta ama koşullandı | `RETRACTIONS.json`, `kategori: daraltma` |
| **vaka** | **14** | katalogdaki hata-**sınıfı** kaydı | `METODOLOJI_KATALOG.md` `## N ·` |

⚠ Vaka ≠ geri çekme: §7 ve §11 hiçbir iddiayı düşürmedi, §14'ün **sonucu ayakta kaldı**
(yalnız gerekçesi düzeltildi). Defterde **18 kayıt** var çünkü aynı iddianın birden çok
söylenişi ayrı kalıntı-deseni ister (`ayni_iddia` alanı sayımdan düşer).
⚠ **Ölçülmüş kör nokta:** 18 kaydın yalnız **8'i** kalıntı taramasına giriyor; kalan
10'u sayım kaydıdır ve etiketsiz kalıntısını hiçbir kapı taramaz. Kapsam genişletmesi
**açık iştir** (`YOL_HARITASI.md`), burada "yapıldı" diye okunmasın.

| Geri çekilen / daraltılan | Yerine geçen sayı | Nasıl gösterilir | Commit |
|---|---|---|---|
| ~~*"Sabit kapasite hiçbir bütçede yakalayamıyor"* (0.95 vs 0.83/0.76)~~ | bütçe eşitlenince fark yok; `fixed_large` +0.016, `fixed_prune` −0.026 (ikisi de null) | `python run_openended.py 0 1 2 3 4 5` — bütçe sütununu oku (2.03× → 1.004×) | F0 |
| ~~*"SAFA head-to-head +0.171, p = 0.031"*~~ | **+0.016** CI [−0.032, +0.076] null; ayakta kalan ACC/etkin nöron **1.6–1.9×** | `python safa_style_baseline.py 0 1 2 3 4 5` | F0 |
| ~~*"SNN gerekli" (C1)*~~ | `flat_linear` eski görevde **1.000** yapıyor | `python run_temporal.py 0 8` | `27b5fad` |
| ~~*"Tamamen yerel"*~~ | ağırlık taşıma var; işaret yeterli (1.42×) | `python eprop.py --ablation` | `53ad864` |
| ~~*"ssm2 BPTT'siz / yerel taban"*~~ | tam-dizi ters-mod adjoint; gerçek BPTT'siz yol SHD'de **0.30** | kod okuması + `docs/locality_claim.md` | `dccb02f` |
| ~~*"Plato + sinyal onarımı self-sizing'i KURTARIYOR" (Senaryo A)*~~ | kayan ~0.08'in tamamı **bütçe farkıydı**; sabit mutlak bütçede +0.017 → **−0.064** | `python run_moat_multiseed.py … --fixed-budget 44000` | `a23c43d` (I1) |
| ~~*"Sabit bütçede adaptive `fixed_prune`'un tespit edilebilir ALTINDA" (I1 −0.064)*~~ | n=12'de **−0.045** CI [−0.097, +0.005] → manşet geri çekildi ⚠ ama *"parite"* de denemez (9/12 negatif) | `python run_moat_multiseed.py 0…11 … --pool-match` | `ded95b6` (L3) |
| ~~*"Senaryo 1 (tahsis nötr) KESİNLEŞTİ"*~~ | blok-ortalamalı protokolde Senaryo 2 çıkıyor → **senaryo ataması protokole bağlı, kesinleştirilemez** | `python run_block_sensitivity.py --block-avg k1_pool_12seed.jsonl --aggregate block_sens.jsonl` | `2d063a2` (M2) |
| ~~*"Arama payı düşerse boşluk doğrudan kapanır"*~~ | 6 noktada **monoton değil** | `bash run_o2_all.sh` | `dcf57da` (O2) |
| ~~*"Self-sizing kapasiteyi bir hiperparametre olmaktan çıkarır"*~~ | kör takvim kontrolü: **+0.005 null** | `bash run_p2_blind.sh` | `a2ceb2f` (P2) |
| ~~*"SHD 0.774"*~~ | temiz protokolde **0.756**; ölçülen yanlılık **+0.035** | `python shd_published_protocol.py` | `8d5f5fb` |
| ~~*"Apoptoz doğruluğu artırıyor (0.773 → 0.789)"*~~ | **yalnız sentetik arena**; gerçek DVS'de −0.045 | `bash run_r2_prune_crit.sh` | `edc49e2` (R2) |
| ~~*O2c "ön-kayıtlıdır"*~~ | doğrulama gerçek ve değerli, ama **git'ten doğrulanamıyor** (hipotez dosyası sonuçlarla aynı commit'te `f374b68`) → *"bağımsız tohumlarda doğrulama"* denir | `git show f374b68 --stat` | `7ffc74d` (P3) |
| ~~*"`act − mag` satırı CI ↔ p ÇELİŞKİSİ taşıyor → kesinleştirilemez"*~~ | **prosedür karışımıydı**: CI ortalama fark üzerinde, `0.0522` ise Wilcoxon (sıralar). CI'ın eşleşen testi (işaret-çevirme) **0.0376** → anlaşıyorlar. ⚠ Satır ayakta ama aynı yön **9/12**, etki büyüklükten | `cd benchmarks && python run_r2_report.py --ref p2_blind_fixed.jsonl act=r2_crit_act.jsonl mag=r2_crit_mag.jsonl magk=r2_crit_magk.jsonl` | `T5` |
| 🟡 ~~*"Self-sizing'in ölçülebilir doğruluk katkısı yok"* (koşulsuz)~~ | **takvime bağlı**: baseline takvimde doğru (−0.043 null), `s4_pass1`'de tersine dönüyor (+0.040 CI [+0.019,+0.059]) | `bash run_o2_confirm.sh` | `O3` (O2c) |
| 🟡 ~~*"Enerjide 14× az"* (niteliksiz)~~ | int8 ANN'e karşı avantaj **kalmaz** (0.7×); tutarlı int8-int8'de 21.0×; **iso-accuracy'de 1.12×**; bellek trafiğiyle **tersine döner** (0.53–0.66×) | `python energy.py` | `0.3` (C2) |

---

## 4 · Metodoloji hattı (HAT B) — çerçeve sayıları ve araçları

| # | Sayı / araç | Komut | Log / çıktı | Commit |
|---|---|---|---|---|
| **M-1** | σ_konfig vs σ_tohum ayrıştırması (A5) + geçerlilik kapısı: offset 0, kayıtlı K1a/L3 değerini **12/12 birebir** üretmeli | `python run_block_sensitivity.py --aggregate block_sens.jsonl --out block_sens.log` | `block_sens.log` | `db86a3e` |
| **M-2** | Blok-ortalamalı protokol + **CI ↔ p çelişki uyarısı** (⚠ T5'te yeniden tanımlandı: gerçek çelişki yalnız CI ile **eşleşen** test anlaşmazsa) ve LOO çevirme sayacı | `python run_block_sensitivity.py --block-avg k1_pool_12seed.jsonl --aggregate block_sens.jsonl` | `m2_block_avg.log` | `2d063a2`, T5 |
| **T-5** | **Eşleşen prosedür çifti**: bootstrap CI ↔ işaret-çevirme permütasyonu (`stats.sign_flip_permutation`, n≤20'de tam 2ⁿ); Wilcoxon ikincil | `cd benchmarks && python run_r2_report.py --ref p2_blind_fixed.jsonl act=r2_crit_act.jsonl mag=r2_crit_mag.jsonl magk=r2_crit_magk.jsonl --out r2_report.log` | `r2_report.log` | T5 |
| **M-3** | **LOO kapısı** — `excludes_zero`'yu çeviren tohumları otomatik raporlar; **iki yönlü** testli (gerçek aykırılı veride tetiklenir, aykırısız veride tetiklenmez) | `python -m pytest tests/test_moat_aggregate.py -q` | — | `bb1380d` |
| **M-4** | **Geri çekme kalıntı kapısı** — ilk koşumunda **4 canlı kalıntı** buldu | `python -m pytest tests/test_retraction_residue.py -q` | — | `f304ba6`, `01a548a` |
| **M-5** | **Bütçe eşleşme kapısı** — her kolun `learn=True` sayısı ±%5 içinde | `python -m pytest tests/test_budget_matching.py -q` | — | F0.6 |
| **M-6** | **Literatür Δ sayımı** — 14 iş, manşet Δ medyanı **2,0 doğruluk puanı**; 6/14 varyans, 3/14 bütçe eşitliyor, 4/14 eşitlemediğini açıkça yazıyor, **0/14** σ_konfig/σ_tohum | (koşum yok; kaynak ar5iv tam metinleri) | `docs/LITERATUR_DELTA.md` | `a6bb2dd` |
| **M-7** | **Eşleşmiş kontrastın blok duyarlılığı** (S2) — `act − magk` konfigürasyon pertürbasyonunda ayakta kalıyor mu | `cd benchmarks && python run_s2_criterion_sens.py 0 1 2 3 4 5 6 7 8 9 10 11 --model ssm2 --thr 0.5 --gpu 1 --dvs-dir C:/dvsdata --grow-mode plateau --fixed-budget 44000 --pool-match --grow-passes 1 --search-strategy s5_blind_fixed --blind-blocks 80,112,64,48,48 --ref act=r2_crit_act.jsonl,magk=r2_crit_magk.jsonl --json s2_criterion_sens.jsonl --out s2_criterion_sens.log` | `s2_criterion_sens.log` | ön-kayıt **`77cd9bf`** → sonuç (S2) |
| **M-8** | **Metodoloji figürleri** F1–F6 | `cd benchmarks && python make_figures_methodology.py` | `figures/figm*.png` | `1e033b7` |

---

## 5 · Figürler

```bash
cd benchmarks && python make_figures.py                 # HAT A (mekanizma): figures/fig*.png
cd benchmarks && python make_figures_methodology.py     # HAT B (metodoloji): figures/figm*.png
```

Veri kaynakları: `benchmarks/figdata.py` (HAT A) ve `benchmarks/figdata_methodology.py`
(HAT B). İkisi de her sayının hangi logdan geldiğini yorum olarak taşır — bir sayı
değişirse önce log yenilenir, sonra veri modülüne taşınır, figür otomatik yenilenir.

---

## 6 · Ham veri arşivi (Zenodo)

`results/` klasörü DOI paketinin iskeletidir: tüm `*.jsonl` ham koşum kayıtları,
`*.log` raporları, `RETRACTIONS.json` ve kataloglar. Yapı ve içerik listesi:
`results/README.md`.

---

## 7 · Bu dosyanın kendi sınırları

1. **GPU koşumları donanıma bağlıdır.** Sayılar RTX 5070 (Blackwell) + CuPy ile
   üretildi. Farklı bir GPU/BLAS'ta **birebir** aynı sayılar beklenmez; beklenen şey
   aynı **işaret ve mertebedir**. Bit-birebir tekrarlanabilirlik yalnız CPU
   kapılarında (`core.py`, `tests_equiv.py`, izolasyon sertifikaları) iddia edilir.
2. **`--fixed-budget` altında `--epochs` atıldır** (`engineering methodology contract` tuzak 8) — komutu
   kopyalarken epoch ekleyip "daha çok eğitim" sanma.
3. **Bazı loglar birden çok turda güncellendi.** Commit sütunu sayının
   **kesinleştiği** commit'i gösterir, dosyanın son değiştiği commit'i değil;
   `git log --follow <log>` tam geçmişi verir.
4. **A6/A7/A11 sentetik arenadadır.** Gerçek olay verisindeki karşılıkları A1–A5'tir
   ve ikisi bazı satırlarda **aynı yönde değildir** (ör. apoptoz: sentetik +0.090,
   gerçek −0.045). Bu bir tutarsızlık değil, iki farklı arenanın sonucudur ve
   **ikisi de raporlanır**.
