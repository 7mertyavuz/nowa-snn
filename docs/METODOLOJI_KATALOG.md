# NOW-A — ölçüm hatası kataloğu: on beş vaka ve genelleştirilebilir kuralları

*28–29 Temmuz 2026 · R3 · S7'de 14., T5'te 15. vakayla genişletildi · Kaynak: `docs/EVIDENCE.md`, `docs/RETRACTIONS.json`, git geçmişi
(`a012cec` … `3aba3dc`), `CHANGELOG.md`*

---

## Bu belge ne DEĞİL

Bir itiraf listesi değil. Her satır, **başka bir grubun kendi deposunda koşabileceği
bir kontrol** üretir. Katkı iddiası şudur:

> Dinamik-yapı ve sürekli-öğrenme literatüründe raporlanan etkiler tipik olarak
> **±0.02–0.10** mertebesindedir (**ölçüldü, S1:** komşu 14 işin manşet Δ medyanı
> **2,0 doğruluk puanı** — `docs/LITERATUR_DELTA.md`). Bu ölçekte, aşağıdaki hata
> sınıflarının her biri
> **ölçülen etkiden büyük** bir sapma üretebilir. Hepsi tespit edilebilir; tespit
> araçları bu depoda açık kaynak ve testle çivili.

**Neden bu vaka serisi ikna edici:** hepsi **kendi işimizden**, hepsi **ölçülmüş**
(tahmin değil), hepsi **tekrarlanabilir** (tek komut) ve hepsi **commitli** — geri
çekmenin tarihi git geçmişinden doğrulanabilir.

⚠ **GPU-saat sütunu bir TAHMİNdir.** Depoda koşum-süresi kaydı tutulmuyor; sayılar
JSONL kayıt sayısından (= tohum-koşumu) ve ölçülmüş bir referanstan türetildi
(5 kollu tek tohum ≈ **122 s**, `GROW_PASSES=1`, RTX 5070; `GROW_PASSES=3`
kollarında ~2–3×). Kesin olan **koşum sayısıdır**, süre değil.

---

## Özet — hata sınıfları

| # | Vaka | Hata sınıfı | Ölçülen sapma | Kim yakaladı |
|---|---|---|---|---|
| 1 | C3/DVS moat bütçesi | **eşleşmemiş eğitim bütçesi** | 2.03× / 3.0× gradyan adımı | biz (kontrol turu) |
| 2 | C1 zamansal görev | **saman-adam baseline** | lineer okuyucu 1.000 yapıyor | biz + dış değerlendirme |
| 3 | SHD 0.774 | **test kümesinde model seçimi** | +0.035 iyimser yanlılık | biz (protokol eşleme) |
| 4 | "BPTT'siz ssm2" | **yanlış mekanizma etiketi** | — (nitel; iddia sınıfı yanlış) | biz (kod okuması) |
| 5 | Senaryo A (plato) | **koşumlar-arası bütçe farkı** | ~%8 bütçe → Δ'nın ~0.08'i | biz (md. 4 şüphesi) |
| 6 | I1 manşeti | **aykırı-tohum duyarlılığı** | tek tohum işareti çeviriyor | biz (elle) → sonra **araç** |
| 7 | Tüm karar satırları | **ölçüm çözünürlüğü** | σ_konfig/σ_tohum = 1.71× | biz (M1 taraması) |
| 8 | Self-sizing | **kararı etkisinden ayırmama** | karar katkısı +0.005 (null) | biz (kör takvim) |
| 9 | H1b sinyal onarımı | **düzeltmeyi ablate etmemek** | 4,1× bütçe, ölçülemez fayda | biz (P1) |
| 14 | `+0.120`'nin gürültü notu | **gürültüyü yanlış tasarım ekseninden almak** | eşleşmiş yayılım 0.205 ≠ tek-kollu 0.115 | dış inceleme → biz (S2) |
| 15 | `act − mag`'ın "CI ↔ p çelişkisi" | **CI'ı yanlış test ailesiyle kıyaslamak** | perm 0.0376 ≠ wilcoxon 0.0522 (aynı veri) | dış inceleme → biz (T5) |

Üstteki dokuz vaka §1–§9'da, 14. ve 15. vaka §14–§15'te ayrıntılı. Ek dört vaka (aynı
disiplinin ürünü, daha küçük) §10–13'te ve tabloya alınmadı.

⚠ **Sayım (T1 sözleşmesi):** bu belge **vaka** sayar — hata sınıfı kaydı. Vaka sayısı
**geri çekme** sayısına eşit değildir ve ondan türetilemez (§7, §11 hiçbir iddiayı
düşürmedi; §14'ün sonucu ayakta kaldı). Kanonik sayılar `docs/RETRACTIONS.json` →
`_sayim_sozlesmesi`; kapı `tests/test_count_consistency.py`.

---

## 1 · Eğitim-bütçesi confound'u — *"eşleşmemiş bütçe"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 GERİ ÇEKİLDİ: ~~*"Kendini-boyutlandıran ağ, sabit kapasiteli ağı bu arenada hiçbir bütçede yakalayamıyor"*~~ (+ iki manşet daha) |
| **Hata sınıfı** | **Eşleşmemiş eğitim bütçesi.** `run_adaptive` büyüme döngüsünün her turunda fazladan bir eğitim geçişi yapıyor, `run_fixed` sabit `EPOCHS` alıyordu. |
| **Ölçülen sapma** | Sentetik arena: adaptive **20.100** vs fixed **9.900** gradyan adımı = **2.03×**. Gerçek DVS: **3.0×** (3600 vs 1200). |
| **Nasıl yakalandı** | Kendi kontrol turumuzda, `run_openended.py`'nin döngüsü satır satır okunurken. Dış hakem değil. Doğrulayıcı ipucu: açıklanamayan bir anomali — `fixed_xlarge` (600 nöron, 0.76) `fixed_large`'dan (300 nöron, 0.83) **kötüydü**; kapasite artarken doğruluğun düşmesi anlamsızdı ve sebebi 600 nöronun 3 epoch'ta yakınsamamasıydı. |
| **Ne kadar sürdü** | Tespit 1 gün; düzeltme + yeniden koşum F0 turu, 2026-07-25 (`a012cec` civarı). ~24 tohum-koşumu (~1 GPU-saat). |
| **Sonuç** | **Üç manşet iddia geri çekildi.** Bütçe eşitlenince SAFA head-to-head +0.171 → **+0.016 (null)**. |
| **⭐ Genelleştirilebilir kural** | **İki yöntemi karşılaştıran her deneyde, her yöntemin `learn=True` ile gördüğü örnek sayısını bir SÜTUN olarak bas ve yayılımı bir eşiğe (≤1.05×) bağla.** Eşitlenemiyorsa çıktıda açıkça yaz. → `engineering methodology contract` "deney protokolü muhasebesi" md. 1–2; kapı `tests/test_budget_matching.py`. |

🔑 **Neden bu vaka merkezî:** literatürde bu tam olarak bilinen ama çözülmemiş bir
zorluktur. Maile ve ark. 2022 ([arXiv:2202.08539](https://arxiv.org/abs/2202.08539))
kendi makalelerinde yazıyor: *"Comparing the cost of growing networks to that of
static networks is difficult."* — Bizim katkımız bir çözüm değil, bir **muhasebe
disiplini**: sayılabilir birimi (`learn=True` çağrısı) sabitle ve her tabloya yaz.

---

## 2 · Saman-adam baseline — *"görev ayırt edici değil"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 GERİ ÇEKİLDİ: ~~*"C1 zamansal görevi SNN'in gerekliliğini gösteriyor"*~~ |
| **Hata sınıfı** | **Saman-adam baseline.** Görev, iddia edilen yeteneği gerektirmiyordu: düz bir lineer sınıflandırıcı `flat_linear` **1.000** yapıyordu. |
| **Ölçülen sapma** | Nitel ama kesin: baseline tavana çarpıyorsa görev hiçbir şey ayırt etmez. |
| **Nasıl yakalandı** | Baseline ailesini genişletince (`run_temporal.py`'ye `flat_linear`/`flat_mlp`/`conv1d` eklendi). Bir "sağlık kontrolü" niyetiyle koşuldu, iddiayı çürüttü. |
| **Ne kadar sürdü** | F1.3, 2026-07-25. Görev yeniden tasarlandı (`make_temporal_bind`: sınıf = (A+B) mod 4, A tam dengeli dolaştırılır → **marjinal sızıntı yapısal olarak sıfır**, lineer okuyucu **tanım gereği** şansta). CPU, ~saatler. |
| **Sonuç** | C1 manşeti **geri çekildi**. Yeni görevde flat_linear 0.271 (şans 0.250) ✓ ama **flat_mlp da 1.000** → "spiking gerekli" hâlâ **denemez**; ayrışan şey lineer vs nonlineer zamansal modeldir. |
| **⭐ Genelleştirilebilir kural** | **Bir görevin ayırt edici olduğunu, iddia edilen yeteneği TAŞIMAYAN en basit modelin şansa yakın kaldığını göstererek KANITLA.** Ve bunu görevi tasarlarken yap, sonuç geldikten sonra değil. Görev sızıntısını *ampirik* değil *yapısal* kapat (denge kurgusuyla), yoksa "bulamadım" ile "yok" karışır. |

---

## 3 · Test kümesinde epoch seçimi — *"iyimser yanlılık"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 DÜZELTİLDİ: ~~*"SHD'de 0.774"*~~ → 0.756 (tüm dokümanlarda) |
| **Hata sınıfı** | **Test kümesinde model seçimi.** `train_shd_gpu`'da `best = max(best, te)` — epoch seçimi TEST doğruluğuna bakıyordu. |
| **Ölçülen sapma** | Temiz protokolde (train'in %10'u validation, seçim yalnız orada) **0.756**; aynı koşumda eski yol **0.792** verirdi → **+0.035 yanlılık ölçüldü**. |
| **Nasıl yakalandı** | Yayınlanmış bir baseline'a (Cramer 2020, [arXiv:1910.07407](https://arxiv.org/abs/1910.07407)) **eşitlenmeye çalışırken**. Kendi arenamızda görünmezdi; dışarıdaki protokolü birebir eşlemek zorunluluğu ortaya çıkardı. |
| **Ne kadar sürdü** | F1.2, 2026-07-25. `shd_published_protocol.py`, tek koşum. |
| **Sonuç** | Sayı **0.774 → 0.756** düzeltildi. Cramer'in RSNN tabanı 0.714 → cümle hâlâ kurulabildi ("onlar 0.714, biz 0.756"), ama best-effort RSNN 0.832 ve LSTM 0.857 üstümüzde. |
| **⭐ Genelleştirilebilir kural** | **Yayınlanmış bir sayıya eşitlenmeyi bir DENEY olarak koş, bir formalite olarak değil** — kendi harness'ında görünmeyen protokol hataları orada ortaya çıkar. Ve `max(best, test)` desenini kod tabanında **grep'le ara**: bu hata ailesi bütçe confound'uyla aynı sınıftandır (her ikisi de "ölçüyü ölçülen şeye sızdırmak"). |

---

## 4 · Yanlış mekanizma etiketi — *"BPTT'siz ssm2"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 GERİ ÇEKİLDİ (K2): ~~*"ssm2 tabanı BPTT'siz / yerel taban"*~~ (3 dokümanda) — doğrusu: tam-dizi ters-mod adjoint |
| **Hata sınıfı** | **Yanlış mekanizma etiketi.** Sayılar doğruydu; onları üreten mekanizmanın adı yanlıştı. |
| **Ölçülen sapma** | — (nitel). Doğru ifade: ssm2 **tam-dizi ters-mod gradyan** kullanır (diagonal-lineer KESİN adjoint, O(log T) paralel-tarama; **online değil**). Gerçekten BPTT'siz yol `eprop.py`'dir ve SHD'de **0.30**'da tavan yapar. |
| **Nasıl yakalandı** | K2 turunda kod okumasıyla (`dccb02f`, 2026-07-27). Hiçbir sayı değişmedi — **bu yüzden tehlikeliydi**: hiçbir test kırılmıyordu. |
| **Ne kadar sürdü** | Yarım gün; koşum yok. |
| **Sonuç** | İfade geri çekildi; `docs/locality_claim.md` yazıldı. **Ve kaçan 3 dosya** doğrudan §11'in (kalıntı kapısı) gerekçesi oldu. |
| **⭐ Genelleştirilebilir kural** | **Bir yöntemin ADI bir iddiadır ve ayrı doğrulanmalıdır.** Sayıları doğrulayan testler etiketi doğrulamaz. Pratik kontrol: makaledeki her mekanizma sıfatı için (*yerel*, *online*, *BPTT'siz*, *tek-geçişli*) **onu ihlal edecek kod yolunu göster** — gösteremiyorsan sıfat doğrudur. |

---

## 5 · Koşumlar-arası bütçe farkı — *"Senaryo A"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 GERİ ÇEKİLDİ: ~~*"Plato kriteri + sinyal onarımı self-sizing'i KURTARIYOR"*~~ (H2, `d866dee`) |
| **Hata sınıfı** | **Koşumlar-arası bütçe farkı.** Koşum-*içi* bütçe eşleşmeliydi (yayılım 1.001×) ama koşumlar-*arası* değildi: plato az büyüdüğü için adaptive'in bütçesi düşüktü (~44,8k vs acc ~48,5k) ve `fixed_*` **ona eşitlendiği için onlar da az eğitim aldı**. |
| **Ölçülen sapma** | ~%8 bütçe farkı. Δ ayrıştırması: acc→plato'da fark +0.098 iyileşti ama bunun **−0.035'i baseline'ın DÜŞMESİNDEN** geliyordu (%36). Sabit mutlak bütçede (I1, N = 44.000) Δ +0.017 → **−0.064**: **kayan ~0.08 tamamen bütçe farkındandı.** |
| **Nasıl yakalandı** | `engineering methodology contract` md. 4 — *"sonuç lehine çıktıysa bir kez daha şüphelen"*. Sonuç bizim lehimizeydi ve tam da bu yüzden ikinci kontrol koşuldu (`a23c43d`, ertesi gün). |
| **Ne kadar sürdü** | H2 → I1 arası **1 gün**; ~24 tohum-koşumu (~1,5 GPU-saat). |
| **Sonuç** | "Senaryo A" **geri çekildi**. Ayakta kalan: plato dezavantajı **yarıya** indiriyor ve TAVAN'a çarpmayı 3.50 → 1.00/5 düşürüyor. |
| **⭐ Genelleştirilebilir kural** | **Bütçe eşleşmesi İKİ eksenlidir: koşum-içi ve koşumlar-arası.** Bir kolun bütçesini rakibin harcamasına bağlarsan, rakip azaldığında **baseline de zayıflar** ve "iyileşme"nin bir kısmı baseline'ın kötüleşmesidir. Ayıran kontrol: **sabit MUTLAK bütçe** (`--fixed-budget`). Ve her Δ'yı iki bileşene ayır: *"ne kadarı bizim yükselmemizden, ne kadarı baseline'ın düşmesinden?"* |

---

## 6 · Aykırı-tohum duyarlılığı — *"tek tohum işareti çeviriyor"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 GERİ ÇEKİLDİ: ~~*"Sabit bütçede adaptive, `fixed_prune`'un tespit edilebilir şekilde ALTINDA"*~~ (I1: Δ = −0.064, CI 0-dışı) |
| **Hata sınıfı** | **Aykırı-tohum duyarlılığı.** n = 6'da tek bir tohumun çıkarılması `excludes_zero` sonucunu çeviriyordu. |
| **Ölçülen sapma** | Havuz eşleşmeli 6 tohumda Δ = −0.042 CI [−0.099, **+0.004**] (null); **tohum 4 çıkarılınca −0.058 CI [−0.118, −0.018] → yeniden 0-dışı**. Yani sonucu tek bir koşum taşıyordu (`fixed_prune` o tohumda 0.401 ortalamadan **0.155**'e çöküyordu). |
| **Nasıl yakalandı** | **Elle** (L1, `aa343a6`): `k1_poolmatched.log`'a bakıp tohum-tohum yeniden hesaplayarak. Elle fark etmeye güvenmek bir protokol açığıydı → **araca gömüldü** (L4, `bb1380d`). |
| **Ne kadar sürdü** | L1 → L2 (teşhis) → L3 (n = 12) → L4 (araç): **1 gün**, dört commit. L3 için 6 yeni tohum × 5 kol (~0,5 GPU-saat). |
| **Sonuç** | n = 12'de kesinleşti: Δ = **−0.045 CI [−0.097, +0.005]** → manşet **GERİ ÇEKİLDİ**. ⚠ Ama "parite" de denemez (9/12 tohum negatif) ve null'u ayakta tutan şey **bizim lehimize** iki iyi koşumdur (tohum 10, 11). |
| **⭐ Genelleştirilebilir kural** | **Her karar satırı için leave-one-out çalıştır ve `excludes_zero`'yu ÇEVİREN tohumları otomatik raporla.** Üç tasarım detayı kritik: (a) **çevirmenin yönü önemsiz** — lehimize çeviren tohum da uyarı üretir; (b) **n < 4'te atla**, yoksa bootstrap çöker ve sahte uyarı basar; (c) kapıyı **iki yönlü** test et — gerçek aykırılı veride tetiklendiği **ve** aykırısız veride tetiklenmediği ayrı ayrı; her zaman uyaran bir uyarı bilgi taşımaz. → `moat_aggregate.leave_one_out`, `tests/test_moat_aggregate.py`. |

📌 **Aracın kendi değerinin kanıtı:** kurulur kurulmaz, **elle bakılmamış** bir satırda
(`adaptive − fixed_large`, 4/6 tohum çeviriyor) kırılganlık buldu — ve o satır n = 12'de
gerçekten düştü (−0.064 0-dışı → −0.043 null). Uyarı **önceden** haber vermişti.

---

## 7 · Ölçüm çözünürlüğü — *"n artırmak yanlış ekseni örnekliyor"*

| Alan | İçerik |
|---|---|
| **İddia** | Bu arenadaki **tüm** ±0.05'lik karar satırları (örtük varsayım: tohum varyansı tek gürültü kaynağıdır) |
| **Hata sınıfı** | **Ölçüm çözünürlüğü / gizli varyans ekseni.** Raporlanan "± tohum" yayılımının büyük kısmı tohum farkı değil, **deneycinin keyfi konfigürasyon seçimiydi**. |
| **Ölçülen sapma** | 12 tohum × 5 blok noktası (`run_block_sensitivity.py`, 120 koşum/kol): tohum-**içi** yayılım medyanı **0.123** (`fixed_prune`) / 0.114 (`fixed_discovered`), aralık 0.064…0.284, **0/12 tohum ≤ 0.05**. Varyans ayrıştırması: **σ_konfig 0.061 vs σ_tohum 0.036 = 1.71×** → tablolardaki yayılımın **varyans olarak %75–81'i** blok seçimi. |
| **Nasıl yakalandı** | L2'de tek bir tohumun (4) çöküşünü teşhis ederken: ±2 nöronluk (≤%2 kapasite) bir pertürbasyon 0.155'i **0.439**'a geri getirdi. M1 bunu 12 tohuma genelledi ve *"tohum 4 aykırı"* hipotezini **eledi** — tohum 4 dağılımın ucu, istisnası değil. |
| **Ne kadar sürdü** | L2 (teşhis) 2026-07-27 → M1 (tarama) aynı gün. **240 koşum** (2 kol × 12 tohum × 5 nokta), ~4–6 GPU-saat — bu turun **en pahalı** ölçümü. |
| **Sonuç** | Askıdaki iki satırın **gerçek gerekçesi** değişti: "iki aykırı tohum" değil, **arena bu çözünürlükte ölçemiyor**. M2 blok-ortalamalı protokolü ekledi ve **yalnız arama-maliyeti satırının protokolden bağımsız** olduğunu gösterdi. |
| **⭐ Genelleştirilebilir kural** | **Yeni bir arena/protokol açarken, iddia kurmadan ÖNCE etki/gürültü oranını ölç:** karar istatistiğini, deneycinin keyfi seçebileceği bir eksende (blok boyutu, katman sayısı, tohum-dışı her şey) küçük pertürbasyonların ürettiği yayılımla karşılaştır. **Etki bu yayılımdan küçükse sonuç ölçülemez sayılır ve n artırmak bunu ÇÖZMEZ** — konfigürasyon varyansı ayrı bir eksendir. |
| **⚠ İkinci kural (M2)** | **Blok-ortalama CI'yı DARALTIR, genişletmez** (σ_t²+σ_k² → σ_t²+σ_k²/k) ve düzeltme **asimetriktir** (yalnız blok boyutu deneyci tarafından türetilmiş kollar ortalanabilir). Bu yüzden null → 0-dışı **dönen** bir satır *"kanıt güçlendi"* diye **okunamaz**. M görev promptu bunun tersini öngörmüştü; matematik ve ölçüm ikisi de promptu yanlışladı. |

---

## 8 · Kararı etkisinden ayırmama — *"kör takvim"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 GERİ ÇEKİLDİ (P2, kör takvim): ~~*"Self-sizing kapasiteyi bir hiperparametre olmaktan çıkarır / doğru boyutu veriden bulur"*~~ (README, one_pager, is_plani, YOL_HARITASI, KONSEY) |
| **Hata sınıfı** | **Kararı etkisinden ayırmama.** Mekanizma iyi sonuç veriyordu, ama bu sonucun *kararın bilgi taşımasından* geldiği hiç sınanmamıştı. |
| **Ölçülen sapma** | Δ(karar veren `s4` − sabit kör takvim `s5_blind_fixed`) = **+0.005 CI [−0.038, +0.052] null**, p = 0.9097, **6/12** tohum, LOO-dayanıklı. Şekil kontrolü (P2b): üniform 70×5 vs 80,112,64,48,48 → **+0.002 null**. |
| **Nasıl yakalandı** | O turunun bıraktığı rahatsız edici gözlemle: *daha AZ arama → daha KÜÇÜK ağ → daha İYİ sonuç*. Bu, mekanizma hikâyesini destekleyen değil **zayıflatan** bir gözlemdir. Ön-kayıt `bc865e9`, sonuç `a2ceb2f` — **ayrı ve önce**. |
| **Ne kadar sürdü** | P turu, 2026-07-28, bir gün. 2 kol × 12 tohum (P2) + 1 kol × 12 (P2b) = 36 tohum-koşumu, ~1,2 GPU-saat. |
| **Sonuç** | Kapsam daraltıldı. **Ayakta kalan: kademeli büyütme + aktiviteye bağlı budama.** ⚠ Ne demek değil: sabit takvimin kendisi bir aramanın ürünüdür — yalnız **çevrimdışı** ve **bir kez**. Reddedilen şey **çalışma-zamanı kararının** değeridir. |
| **⭐ Genelleştirilebilir kural** | **Bir mekanizmanın "kararı" ile "etkisi" ayrı ölçülür.** Ayıran kontrol: aynı yörüngeyi **karar almadan** koş. Üç tasarım şartı: (a) **sızıntı yok** — sabit takvim, test edilecek tohumlardan AYRI tohumlardan türetilmeli (P2: kaynak 12–23, test 0–11); (b) **kontrol vacuous olmamalı** — takvime karar veren koşumun bulduğu değeri verirsen yörünge **özdeş** çıkar (aşağıda §9'un keşfi) ve kontrol boştur; bilgi taşıyan kol **tohumdan bağımsız sabit** takvimdir; (c) öngörüyü **koşumdan önce, ayrı bir commit'te** yaz. |

---

## 9 · Düzeltmenin kendisini ablate etmemek — *"H1b → P1"*

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 DARALTILDI: ~~*"Büyüme sinyali gürültülüydü; blok başına eğitim geçişini 1 → 3 yapmak onu onardı"*~~ (H1b, `acb7c28`) — ve bu düzeltme sonraki **her** koşuma bindi |
| **Hata sınıfı** | **Düzeltmenin kendisini ablate etmemek.** Bir hatayı düzelten değişiklik, kendisi bir hiperparametre seçimidir ve **onun da ablasyonu gerekir**. H1b kendi notunda *"⚠ Bu bütçeyi ARTIRIR"* diyordu ama sabit bütçe altında bu artışın **nihai eğitimden çalındığı** ölçülmedi. |
| **Ölçülen sapma** | Arama payı **%17,0 → %69,8** (4,1×) — ve J2'nin "arama maliyeti" manşeti tam olarak buradan doğdu. Sayılar tutarlı: 30,8×3 / 21,8×1 = **4,24×** ≈ 69,8/17,0 = **4,1×**. Buna karşılık P1'in ölçtüğü sinyal kazancı: Δ(yumuşatılmış ardışık-fark std) = **+0.002 CI [−0.010, +0.014] null** (n = 120 çift). |
| **Nasıl yakalandı** | O2'de `s4_pass1` (`GROW_PASSES` 3 → 1) **hem arama payını düşürüp hem doğruluğu artırınca**. Yani düzeltmeyi geri almak daha iyi sonuç verdi. P1 (`d2fa6d3`) sinyal tarafını ayrıca ölçtü — **yeni koşum gerekmedi**, mevcut logların 240 izi ayrıştırıldı (sıfır GPU). |
| **Ne kadar sürdü** | H1b (2026-07-26) → P1 (2026-07-28): **iki gün ve dört tur** boyunca yanlış bir "maliyet" hikâyesi taşındı. |
| **Sonuç** | *"J2'nin ölçtüğü %69,8'lik arama payı bir doğa yasası değil, bir hiperparametre seçiminin sonucuydu."* O2c'de `s4` bağımsız tohumlarda doğrulandı (+0.078, n = 24, LOO temiz). |
| **⭐ Genelleştirilebilir kural** | **Bir düzeltme uyguladığında, onu ABLATE eden kolu da koş — özellikle düzeltme bir kaynak kalemini (bütçe, bellek, gecikme) artırıyorsa.** Aksi halde düzeltmenin maliyeti sonraki tüm turların ölçümüne sessizce biner ve o maliyet **yeni bir bulgu gibi** okunur. Ek kural: **yeni bir "maliyet" metriği tanımlarken, o maliyeti ÖDEMEYEN bir kol koş** — hesabın gerçekten kaybolup kaybolmadığını yalnız o gösterir (P2: kör kolda arama payı %0 ama döngü bütçesi 7663 olarak DURUYOR). |

---

# Ek vakalar — aynı disiplinin ürünü

## 10 · Muhasebe parametresinin modele sızması — *"init ölçeği ↔ ön-tahsis havuzu"* (K1)

**Hata sınıfı:** gizli protokol asimetrisi. `spiking_ssm2` blok-*i*>0'ın init ölçeğini
`gin/√capacity` alıyordu ve `capacity` **ön-tahsis havuzudur** — kaç slot ayrıldığı,
yani bir **muhasebe parametresi**, modelin bir özelliği değil. `run_adaptive` 768 slot
ayırırken `run_fixed` ~512 ayırıyordu → **aynı mimari %22,5 farklı ağırlıkla
başlıyordu** (√(768/512) = 1.2247).

**Kapsam:** J1'in bir dipnotunda not edilmişti; K1'de ölçüldü ve kapsamı beklenenden
**geniş** çıktı — asimetri **tüm DVS moat ailesinde** vardı (I1'in −0.064 ve −0.127'si
dahil). Havuz eşleşince arama maliyeti −0.100 → **−0.082** (atıf ayakta) ama I1'in
−0.064'ü 0-dışı olmaktan **çıktı**.

⭐ **Kural:** **Bütçe gibi HAVUZU da (ve genel olarak her tahsis/muhasebe
parametresini) tabloya yazdır.** Ve bir muhasebe parametresi model davranışına
giriyorsa bu bir **tasarım hatasıdır**, kontrol edilecek bir değişken değil — kalıcı
düzeltme `NOWA_INIT_SCALE=ref`. ⚠ İkincil kural: havuz eşlemesi RNG **çekiliş
uzunluğunu** da değiştirir → kayma "asimetrinin kalkması + yeni gürültü" toplamıdır ve
n = 6 ikisini ayıramaz.

## 11 · Geri çekme kalıntısı — *"elle tarama üç kez eksik kaldı"* (N1)

**Hata sınıfı:** düzeltmenin yayılmaması. `docs/EVIDENCE.md` düzeltiliyor ama eski
hâli **başka** dokümanlarda etiketsiz kalıyordu. Üç kez tekrarladı: K2 (3 dosya),
M3 takip (4 dosya), M sonrası (3 dosya). Dürüstlük sözleşmesi *"tüm dokümanlarda ara"*
diyordu ama bunu **hiçbir şey zorlamıyordu**.

**Ölçülen sapma:** kapı ilk koşumunda **4 canlı kalıntı** buldu — biri
(`docs/NOWA_VS_MAMBA.md`) K2'nin gözünden kaçan **dördüncü** dosyaydı. Yani elle
taramanın eksikliği **ölçülmüş bir olgudur**, bir kanaat değil.

⭐ **Kural:** **Geri çekmeleri makine-okunur bir kayda düş ve CI'da tara.**
`docs/RETRACTIONS.json` + `tests/test_retraction_residue.py`. Üç tasarım detayı:
(a) kapı iddiayı **silmeni istemez** — `~~üstü çizili~~` + düzeltme notu geçer;
(b) `yasak_desen` ile `izinli_baglam` **kesişmemeli**, yoksa kapı kendi kendini
geçirir (J1b'nin vacuous-kontrol tuzağının aynısı, ayrıca assert edilir);
(c) ⚠ **kapının kendi kör noktaları var ve yazılmalı** — deponun İngilizce
dokümanlarını ilk sürüm kaçırdı (dil kapsamı), ve **tek hücreye sıkışmış çok-iddialı
tablo satırlarında** bir geri-çekme etiketi diğerini **maskeliyor**.

## 12 · Varsayılmış dozaj-yanıt — *"arama payı düşerse boşluk kapanır"* (O2)

**Hata sınıfı:** ölçülmemiş monotonluk varsayımı. J2 arama payını ölçtü (%69,8) ve
dokümanlar *"bu pay düşerse boşluk doğrudan kapanır"* diye yazdı — tek yönlü bir
dozaj-yanıt **varsayarak**.

**Ölçülen sapma:** beş takvim × 12 tohum. Arama payı %69,8 → %2,6 arasında gezerken
boşluk −0.075 / −0.051 / −0.020 / **−0.113** / −0.036 / **+0.024** — **monoton değil**.
`s3_warm` payı %10,6'ya indirdiği hâlde boşluğu **büyüttü**.

⭐ **Kural:** **Bir metriği düşürmenin sonucu iyileştireceğini VARSAYMA — dozaj-yanıtı
en az üç noktada ölç.** İki nokta bir eğri çizmez.

## 13 · "Ön-kayıtlı" demenin doğrulanabilir olmaması (P3)

**Hata sınıfı:** doğrulanamayan metodoloji iddiası. O2c *"ön-kayıtlı doğrulama"* diye
yazılmıştı ama hipotezleri taşıyan dosya (`run_o2_confirm.sh`) **sonuçlarla aynı
commit'teydi** (`f374b68`) → hipotezin koşumdan önce sabitlendiği **git geçmişinden
doğrulanamıyordu**. Sayılar değişmedi, doğrulama gerçekten yapıldı ve değerlidir; yanlış
olan **kelimeydi**.

⭐ **Kural:** **"Ön-kayıtlı" bir SÜREÇ iddiasıdır; artefaktı sonuçlardan AYRI ve ÖNCE
commitle.** P turunda uygulandı (`bc865e9` → `a2ceb2f`) ve R2'de tekrarlandı. Zayıf
ön-kayıt (hipotezin daha önceki bir commit'te sayısal olarak yayımlanmış olması) da
değerlidir ama **öyle adlandırılmalıdır**.

## 14 · Gürültü tahminini yanlış tasarım ekseninden almak — *"eşleşmiş ↔ eşleşmemiş"* (S2)

| Alan | İçerik |
|---|---|
| **İddia** | 🟡 GEREKÇESİ DÜZELTİLDİ: ~~*"+0.120, M1'in tohum-içi yayılımıyla (0.123) aynı mertebede"*~~ (üç dokümanda, R2 sonrası) |
| **Hata sınıfı** | **Gürültü tahminini yanlış tasarım ekseninden almak.** Karşılaştırılan iki sayı aynı eksenden gelmiyordu: M1'in 0.123'ü **TEK kolun eşleşmemiş** yayılımı, +0.120 ise aynı blok noktasında koşan iki kolun **eşleşmiş** farkı. Eşleşmiş tasarımda ortak gürültünün iptal olması *beklenir* — dolayısıyla ikisini yan yana koymak, ölçülmemiş bir varsayıma dayanıyordu. |
| **Ölçülen sapma** | 12 tohum × 5 blok noktası × 2 kriter = **120 koşum** (`run_s2_criterion_sens.py`, ön-kayıt `77cd9bf`). Eşleşmiş farkın tohum-içi yayılımı **0.205** (aralık 0.144…0.420); tek-kollu yayılımlar `act` **0.115**, `magk` **0.199**. **İptal oranı 0.77×** — eşleşme gürültüyü azaltmıyor, **artırıyor**. ✅ **T3 (bağımsız tohumlar 12–23, 120 koşum daha, spec sabit): iptal oranı yine 0.77×** → artefakt değil, tekrarlanabilir bir olgu. Birleşik n = 24: yayılım 0.199, oran 0.76×. |
| **Nasıl yakalandı** | Dış inceleme notun *gerekçesini* sorguladı; S2 onu ölçtü. ⚠ **Ve ölçüm, incelemenin öngörüsünü de yanlışladı** (aşağıda). |
| **Ne kadar sürdü** | S2, 2026-07-28, ~1 saat GPU (120 koşum). Ön-kayıt sonuçlardan ayrı commitlendi. |
| **Sonuç** | Notun **sonucu ayakta** (0.205 > 0.107) ama **gerekçesi yanlıştı**. Ayakta kalan doğru ifade: *tek bir blok noktasında `act − magk` farkının **işareti güvenilir değildir** (~~12 tohumun 5'inde~~ **6'sında** bir offset'te sıfırın altına iniyor — T2 düzeltmesi, eski sayı ham logdan yanlış aktarılmıştı; en kötüsü −0.140); güvenilir olan **blok noktaları üzerinden ortalanmış** farktır* — **+0.104** CI [+0.083, +0.124], p < 0.0001, **24/24 tohum**, LOO temiz (T3 ile n = 12 → 24; keşifte +0.107, doğrulamada +0.101). İddia *"her konfigürasyonda daha iyi"* değil, *"blok seçimi üzerinden ortalamada daha ucuz"*. |
| **⭐ Üçüncü kural (T2)** | **Bir sonucu zayıflatan bir sınır bulduğunda, aynı veriden KARAR-İLGİLİ okumayı da çıkar — yoksa doğru bir uyarı yanlış bir izlenim bırakır.** *"12 tohumun 6'sında bir offset negatife iniyor"* doğrudur ve uygulayıcıya *"bu kriter yazı-tura"* diye okunur. Aynı 120 koşumun hücre düzeyi bunu ölçer: `act` **49/60 hücrede (%82)** kazanıyor, medyan **+0.098**. İkisi farklı soruya cevap — *"ortalamada ne kazanırım"* (+0.107, 12/12) vs *"tek denemede ne riske girerim"* (%82, en kötü −0.140) — ve **ikisi birden** yazılır. ⚠ Oran bir test değildir: 60 hücre bağımsız değil (tohum başına 5), üzerine p kurulamaz. |
| **⭐ Genelleştirilebilir kural** | **Bir sonucu gürültüyle kıyaslamadan önce, gürültü tahmininin AYNI TASARIM EKSENİNDEN geldiğini doğrula — ve "eşleşmiş tasarımda gürültü iptal olur" diyeceksen, İPTALİ ÖLÇ.** İptal, iki kolun pertürbasyona **benzer** tepki vermesini gerektirir; benzemiyorlarsa varyanslar iptal olmak yerine **toplanır**. Ölçüm iki satır: her kolun σ_konfig'i ayrı ayrı, ve farkın σ_konfig'i. Oran 1'e yakınsa iptal **yoktur**. |
| **⚠ İkinci kural (iki yönlü)** | Bu hata sınıfı **simetriktir** ve bu yüzden *"fazla-hedge'leme"* diye adlandırılmamalıdır. Yanlış eksenden alınmış bir gürültü tahmini sonucu **zayıflatabileceği gibi güçlendirebilir** de — burada tesadüfen doğru yöne işaret etti (0.205 gerçekten 0.107'den büyük), ama bunu *bilmiyorduk*; ölçene kadar not **gerekçesiz** bir kanaatti. On iki geri çekmeden sonra refleksif zayıflatma riski gerçektir, ama düzeltmesi *"daha az hedge et"* değil, **"hedge'ini de ölç"**tür. |

📌 **Bu vakanın kendine dönük dersi (ve prompt kaydı).** S görev promptu bu maddeyi
*"refleksif fazla-hedge'leme"* hata sınıfı olarak öngörüyor ve
*"+0.120 gerçek bir sonuçtu ama yanlış gerekçeyle zayıflatıldı"* diyordu.
**Ölçüm bunu YARIM doğruladı:** gerekçe gerçekten yanlıştı ✅, ama sonuç
gerçekten *zayıflatılmalıydı* — çünkü ölçülen eşleşmiş yayılım (0.205) etkiden
(0.107) **büyük** çıktı ❌. Yani prompt'un beklediği yön tutmadı ve madde ona göre
yazıldı. Bu, §7'nin M2 dipnotuyla aynı desendir: *görev promptu bir sonucu öngördü,
ölçüm onu yanlışladı, ve doğru olan ölçümdür.* Bir vaka serisinin değeri tam da
öngörüleri **koşumdan önce yazıp sonucu değiştirmemekten** gelir.

---

## 15 · Bir CI'ı yanlış test ailesiyle kıyaslamak — *"CI ↔ p çelişkisi" aslında prosedür karışımı* (T5)

| Alan | İçerik |
|---|---|
| **İddia** | 🔴 GERİ ÇEKİLDİ: ~~*"`act − mag` satırı CI ↔ p ÇELİŞKİSİ taşıyor (CI 0-dışı ama p = 0.0522) → kesinleştirilemez"*~~ — ve aynı çerçeveleme M2'nin tahsis kalitesi ve O2c'nin H3 satırlarına da uygulanmıştı |
| **Hata sınıfı** | **Bir güven aralığını, farklı bir istatistiği test eden bir p ile kıyaslamak.** CI `paired_bootstrap_diff`'ten geliyordu ve eşleşmiş farkın **ORTALAMASI** üzerinde kuruluydu; `0.0522` ise `wilcoxon_signed_rank`'tan geliyordu ve **SIRALAR** üzerinde çalışıyordu (büyüklüğü atar). İkisinin anlaşmaması bir çelişki değil, **beklenen** bir farktır. |
| **Ölçülen sapma** | Aynı veri (n = 12), dört prosedür: bootstrap CI **[−0.080, −0.010]** (0-dışı) · **işaret-çevirme permütasyonu p = 0.0376** (CI'ın *eşleşen* testi, tam 2¹² = 4096 desen) · Wilcoxon p = **0.0522** · işaret testi p = **0.1460**. Yani "çelişki" tamamen **hangi p'nin seçildiğine** bağlıydı. |
| **Nasıl yakalandı** | **Dış inceleme** ham veriden dört sayıyı yeniden hesapladı ve `0.0522`'nin ne CI'ın testi ne de işaret testi olduğunu gösterdi. ⚠ Depo bu satırı **dört turdur** taşıyordu ve hiçbir kapı çalmıyordu — çünkü kapı (`print_block_averaged`) tam da yanlış çifti kontrol ediyordu. |
| **Ne kadar sürdü** | T5, 2026-07-29, ~1 saat. **Yeni koşum YOK** (sıfır GPU); mevcut `r2_crit_*.jsonl` yeniden analiz edildi. |
| **Sonuç** | Etiket **kaldırıldı** ve satır ayakta: kör takvimde aktiviteye bağlı budama doğruluğu **0.045 DÜŞÜRÜYOR**. 🔴 **Düzeltme bizim ALEYHİMİZE olan sayıyı sağlamlaştırdı** — prosedür karışımı apoptozun doğruluk maliyetini *gizliyordu*. ⚠ Ama satır **güçlenmedi**: aynı yön yalnız **9/12**, işaret testi null, etki **tutarlılıktan değil BÜYÜKLÜKTEN** geliyor → *"12/12 tohum aynı yönde"* diye **satılamaz**. ⭐ **Ve düzeltme vacuous değil:** aynı araç I1'in blok-ortalamalı satırında **GERÇEK** çelişki buldu (perm p = 0.087 > 0.05) → L3'ün geri çekmesi **ayakta**, artık doğru gerekçeyle. |
| **⭐ Genelleştirilebilir kural** | **Bir CI'ı yalnız KENDİ hipotez testiyle kıyasla ve çifti depoda TEK bir yere yaz.** Bootstrap CI ortalama fark üzerindeyse eşleşen testi **işaret-çevirme permütasyonudur**; Wilcoxon ayrı bir ailedir ve ikincil olarak, **öyle etiketlenerek** raporlanır. Pratik: raporda iki p **ayrı sütun** (`perm=` / `wilc=`). Ve anlaşmazlığı otomatik yorumla: CI+perm anlaşıp Wilcoxon anlaşmıyorsa bu bir çelişki değil, *"etki tutarlılıktan değil büyüklükten geliyor"* demektir — satır ayakta kalır ama **başka bir cümleyle** satılır. → `stats.sign_flip_permutation`, `moat_aggregate.ci_p_notu`, kapı `tests/test_matched_test_pair.py`. |
| **⚠ İkinci kural (yön dönüştürme)** | **Raporun "aynı yön" sayısını KENDİSİ bassın; dönüştürmeyi okuyucuya bırakma.** R2 raporu yalnız *"3/12 pozitif"* basıyordu; Δ negatif olduğu için `EVIDENCE.md` tablosuna *"aynı yön 3/12"* diye girdi — doğrusu **9/12**. Depo tarandı ve **ikinci** bir vaka bulundu (`magk` budaması satırı: 1/12 → **11/12**). İkisi de aynı sebepten. Bu, §11'in (kalıntı) ve T1'in (sayım) kardeşidir: **elle yapılan her dönüştürme er geç ters yapılır.** |

📌 **Bu vakanın §14 ile ilişkisi — aynı hatanın aynadaki görüntüsü.** §14'te gerçek bir
sonuç **yanlış eksenden alınmış bir gürültü tahminiyle** zayıflatılmıştı; burada gerçek
bir sonuç **yanlış aileden alınmış bir p ile** bastırıldı. İkisi de *"kıyası nereden
aldın?"* sorusunun cevapsız kalmasıdır ve ikisi de **simetriktir** — yanlış kıyas bir
sonucu zayıflatabileceği gibi güçlendirebilir de. §14 bunu gürültü ekseninde söylüyordu;
§15 test ailesinde söylüyor. ⚠ Ve ikisi de **dış inceleme** tarafından yakalandı, kendi
kapılarımız tarafından değil — bu vaka serisinin kendi kör noktası budur ve yazılmalıdır.

---

## Kontrol listesi — başka bir depoya taşınabilir hâli

Bir karşılaştırmalı deney koşmadan **önce**:

1. **Bütçe.** Her kolun `learn=True` örnek sayısı bir sütun; yayılım ≤1.05×. Koşum-içi
   **ve** koşumlar-arası (§1, §5).
2. **Havuz / tahsis.** Model davranışına giren her muhasebe parametresi de sütun (§10).
3. **Çözünürlük.** Karar istatistiğini, deneycinin keyfi seçtiği bir eksendeki küçük
   pertürbasyonun yayılımıyla karşılaştır. Etki daha küçükse **ölçülemez** (§7).
4. **Baseline saman-adam değil.** İddia edilen yeteneği taşımayan en basit model
   şansa yakın olmalı (§2).
5. **Seçim sızıntısı yok.** Epoch/model seçimi test kümesine bakmasın (§3).
6. **Ayrıştırma.** Yöntem iki şey yapıyorsa, her birini tek tek baseline'a veren bir
   kontrol yaz (`fixed_prune`, `fixed_discovered`).
7. **Karar ≠ etki.** Aynı yörüngeyi karar almadan koş; takvimi **ayrı tohumlardan**
   türet; kontrolün vacuous olmadığını kanıtla (§8).
8. **Karıştırma.** "Eşleşme değerli" diyeceksen, aynı parçaları **yanlış** hedeflere
   dağıtan kolu koş (J1b/O2b; literatürde Frankle 2020'nin shuffle ablation'ı).
9. **Düzeltmeyi ablate et.** Uyguladığın her düzeltme için onu geri alan bir kol (§9).
10. **Dozaj-yanıt.** En az üç nokta (§12).

Sonuç geldikten **sonra**:

11. **Leave-one-out** her karar satırında; çevirmenin **yönü önemsiz** (§6).
12. **p ikincil.** n = 6'da ulaşılabilir en küçük iki-yönlü Wilcoxon p **0.031**'dir;
    `p = 0.031` "çok anlamlı" değil, "**6/6 tohum aynı yönde**" demektir.
13. **Lehine çıktıysa bir kez daha şüphelen.** 6/6 tutarlılık, gerçek ama küçük bir
    etkiden çok sistematik bir protokol farkına benzer (§1, §5).
14. **Geri çekmeyi makineye tarat**, elle değil (§11).
15. **"Ön-kayıtlı" diyorsan artefaktı önce commitle** (§13).
16. **Gürültü tahminin sonucunla AYNI tasarım ekseninde mi?** Eşleşmiş bir kontrastı
    eşleşmemiş bir yayılımla kıyaslama; *"eşleşmede gürültü iptal olur"* diyeceksen
    **iptali ölç** — iki kolun σ_konfig'i benzemiyorsa varyanslar toplanır (§14).
17. **CI'ı yalnız KENDİ testiyle kıyasla.** Bootstrap CI ortalama fark üzerindeyse
    eşleşen testi **işaret-çevirme permütasyonudur**; Wilcoxon ayrı bir ailedir ve
    ikincil olarak, **öyle etiketlenerek** raporlanır. İki p'yi ayrı sütun bas.
    Anlaşmazlık otomatik yorumlansın: CI+perm anlaşıp Wilcoxon anlaşmıyorsa bu bir
    çelişki değil, *"etki tutarlılıktan değil büyüklükten geliyor"* demektir (§15).
18. **İki protokol anlaşmıyorsa ÜÇÜNCÜSÜNÜ HAKEM OLARAK KOŞMA.** Sonra hangisiyle
    anlaşırsa onu raporlamak, bu belgenin anlattığı hata sınıfının ta kendisidir
    (protokol alışverişi — §3'ün "ölçüyü ölçülen şeye sızdırmak" ailesinden).
    *"Protokole bağlı → kesinleştirilemez"* bir **eksiklik değil, ölçülmüş bir
    sonuçtur** ve öyle raporlanır. Üçüncü bir protokol ancak **anlaşmazlığın
    sebebini** sınıyorsa meşrudur (ör. hangi varyans bileşeninin marjinalize
    edildiğini) ve o zaman da hakem değil, **teşhis** olarak yazılır. (M2 → T
    turunda kalıcı kural yapıldı.)
19. **Bir sınır yazdığında, aynı veriden KARAR-İLGİLİ okumayı da çıkar.**
    *"12 tohumun 6'sında bir konfigürasyonda işaret dönüyor"* doğru olabilir ve
    uygulayıcıya *"yazı-tura"* diye okunur; aynı veride hücre düzeyi kazanma oranı
    (**49/60 = %82**) o izlenimi düzeltir. Yalnız birincisi under-claim, yalnız
    ikincisi over-claim üretir — **ikisi birden** yazılır. ⚠ Oran bir test değildir
    (hücreler bağımsız değil); çıkarım tohum düzeyindeki eşleşmiş CI'da kalır. (T2.)

---

## Araçlar (açık kaynak, testle çivili)

| Araç | Ne yapar | Kapı |
|---|---|---|
| `run_openended.Budget`, `_learn()`/`_batch()` | `learn=True` çağrılarını sayar | `tests/test_budget_matching.py` |
| `moat_aggregate.leave_one_out` / `print_loo` | LOO çevirme uyarısı (iki yönlü) | `tests/test_moat_aggregate.py` |
| `run_block_sensitivity.py` | σ_konfig vs σ_tohum ayrıştırması | offset 0 kayıtlı değeri birebir üretmeli |
| `moat_aggregate.print_block_averaged` | blok-ortalamalı protokol + CI↔p çelişki uyarısı | `tests/test_moat_aggregate.py` |
| `moat_aggregate.misassign` (`fixed_shuffled`) | karıştırma kontrolü | permütasyon kimliğe eşit olamaz |
| `--blind-blocks` / `--blind-from` (`s5_blind_*`) | kör takvim: büyüme var, karar yok | `tests/test_search_strategy.py` |
| `--prune-crit act\|mag\|magk` | budama kriteri ayıran kontrolü (R2) | `tests/test_prune_crit.py` |
| `tests/test_retraction_residue.py` + `RETRACTIONS.json` | geri çekme kalıntısı taraması | kendisi kapı |
| `stats.py` (`min_two_sided_p`) | ulaşılabilir en küçük p'yi döndürür | — |
| `run_s2_criterion_sens.py` | EŞLEŞMİŞ kontrastın konfigürasyon duyarlılığı (iptal olup olmadığını ÖLÇER) | offset 0 kayıtlı R2 değerini birebir üretmeli (12/12) |
