"""I3 kapısı — chunk birleştirme script'e taşındı; elle stats.py çağrısı bitmeli.

Bu test SÖZLEŞMEYİ çivi:
  1. `load_jsonl` aynı tohum iki kez yazılırsa SONuncusunu tutar (yeniden koşum
     eskisini geçersiz kılar) — `run_openended.load_jsonl` ile aynı.
  2. `moat_summary`/`ablation_summary`, gerçek H2/H3 tohum değerleriyle beslendiğinde
     ELLE raporlanan Δ'ları birebir üretir (mean_diff deterministik; CI'ın 0'ı dışlaması
     stabil). Bu, "script'ten üretilemeyen bir sayı hataların saklandığı yerdir"
     riskini kapatır (I3 kabul ölçütü).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import moat_aggregate as agg  # noqa: E402


def test_load_jsonl_dedup_last_wins(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(
        json.dumps({"seed": 0, "adaptive": 0.10}) + "\n" +
        json.dumps({"seed": 1, "adaptive": 0.20}) + "\n" +
        json.dumps({"seed": 0, "adaptive": 0.99}) + "\n",   # seed 0 YENİDEN → bu geçerli
        encoding="utf-8")
    recs = agg.load_jsonl(str(p))
    assert [r["seed"] for r in recs] == [0, 1]              # sıralı, tekilleştirilmiş
    assert recs[0]["adaptive"] == 0.99                      # sonuncusu kazandı


# --- gerçek H2 plato tohum değerleri (dvs_moat_plateau.log) ---
_H2_PLAT_ADAPT = [0.295, 0.364, 0.318, 0.451, 0.428, 0.360]
_H2_PLAT_FP = [0.409, 0.352, 0.360, 0.375, 0.242, 0.379]
_H2_PLAT_FL = [0.436, 0.432, 0.417, 0.409, 0.333, 0.420]


def _moat_recs(adapt, fp, fl, fd=None):
    recs = [{"seed": i, "adaptive": a, "fixed_small": 0.2, "fixed_large": l,
             "fixed_prune": p, "adapt_eff": 268, "fprune_eff": 350, "n_cap": 1,
             "bud_a": 44279, "bud_s": 44299, "bud_l": 44299, "bud_p": 44299}
            for i, (a, p, l) in enumerate(zip(adapt, fp, fl))]
    if fd is not None:                       # J1: fixed_discovered'lı yeni kayıt şeması
        for r, d in zip(recs, fd):
            r.update({"fixed_discovered": d, "fdisc_eff": 340, "bud_d": 44299,
                      "search_pct": 40.0})
    return recs


def test_moat_summary_reproduces_manual_h2_plateau():
    s = agg.moat_summary(_moat_recs(_H2_PLAT_ADAPT, _H2_PLAT_FP, _H2_PLAT_FL))
    assert s["n"] == 6
    assert abs(s["adaptive"][0] - 0.369) < 1e-3
    assert abs(s["fixed_prune"][0] - 0.353) < 1e-3
    # elle raporlanan Δ(adaptive−fixed_prune) = +0.017 (H2 değişken-bütçe)
    assert abs(s["d_prune"]["mean"] - 0.017) < 1e-3
    assert s["d_prune"]["excl0"] is False                  # H2'de null'dı


# --- J1: fixed_discovered senaryo kuralı ------------------------------------
# `fixed_discovered − fixed_prune` işareti, J1'in üç senaryosunu belirler ve
# EVIDENCE.md/is_plani.md'ye hangi cümlenin yazılacağını doğrudan seçer. Bu
# eşleme yanlışsa doğru ölçüm YANLIŞ sonuca yazılır — o yüzden çivileniyor.
def test_j1_senaryo_kurali_uc_yonu_de_dogru_esliyor():
    fp = [0.30, 0.32, 0.34, 0.36, 0.38, 0.40]
    ad = [0.20] * 6
    # (1) NÖTR: bulunan dağılım üniformla aynı → CI 0'ı içerir
    s1 = agg.moat_summary(_moat_recs(ad, fp, fp, fd=list(fp)))
    assert s1["scenario"][0] == 1 and s1["d_alloc"]["excl0"] is False
    # (2) BULUNAN İYİ: her tohumda üniformun üstünde
    s2 = agg.moat_summary(_moat_recs(ad, fp, fp, fd=[x + 0.06 for x in fp]))
    assert s2["scenario"][0] == 2 and s2["d_alloc"]["mean"] > 0
    # (3) BULUNAN KÖTÜ: her tohumda üniformun altında → mevcut yazım doğrulanır
    s3 = agg.moat_summary(_moat_recs(ad, fp, fp, fd=[x - 0.06 for x in fp]))
    assert s3["scenario"][0] == 3 and s3["d_alloc"]["mean"] < 0
    # arama maliyeti = adaptive − fixed_discovered (aynı mimari, tek fark arama)
    assert abs(s1["d_disc"]["mean"] - (0.20 - float(sum(fp) / 6))) < 1e-9


def test_eski_kayitlar_fixed_discovered_OLMADAN_da_ozetlenebiliyor():
    """Geriye uyum: I1/H2 JSONL'lerinde `fixed_discovered` yok; `--aggregate`
    onları hâlâ okuyabilmeli (yoksa tarihsel chunk'lar birleştirilemez)."""
    s = agg.moat_summary(_moat_recs(_H2_PLAT_ADAPT, _H2_PLAT_FP, _H2_PLAT_FL))
    assert "d_alloc" not in s and "scenario" not in s
    assert abs(s["d_prune"]["mean"] - 0.017) < 1e-3


# --- gerçek H3 ablation tohum değerleri (ablation_2x2.log) ---
_ABL = {
    "full": [0.965, 0.965, 0.927, 0.99, 0.833, 0.748],
    "no_grow": [0.996, 0.994, 0.977, 0.952, 0.744, 0.935],
    "no_prune": [0.99, 0.84, 0.885, 0.863, 0.775, 0.533],
    "no_freeze": [1.0, 1.0, 0.879, 0.998, 0.988, 0.998],
    "no_replay": [0.152, 0.098, 0.138, 0.083, 0.083, 0.163],
    "no_replay_no_freeze": [0.167, 0.167, 0.206, 0.167, 0.215, 0.167],
}


def test_ablation_summary_reproduces_manual_2x2():
    recs = [{"seed": i, **{k: _ABL[k][i] for k in _ABL}} for i in range(6)]
    s = agg.ablation_summary(recs)
    # elle raporlanan 2×2: no_replay − no_replay_no_freeze = −0.062, CI 0'ı dışlıyor
    assert abs(s["d_2x2"]["mean"] - (-0.062)) < 1e-3
    assert s["d_2x2"]["excl0"] is True
    # taşıyıcı: full − no_replay = +0.785
    assert abs(s["d_full"]["no_replay"]["mean"] - 0.785) < 1e-3
    assert s["d_full"]["no_replay"]["excl0"] is True
    # nörogenez null: full − no_grow, 0 içinde
    assert s["d_full"]["no_grow"]["excl0"] is False


# --- J1 takip kontrolü: aynı boyutlar, YANLIŞ görev ataması -------------------
def test_misassign_ayni_cok_kumeyi_korur_ve_kimlige_ESIT_DEGIL():
    """Kontrolün geçerliliği iki şeye bağlı: (1) blok çok-kümesi birebir korunmalı
    (yoksa toplam kapasite/apoptoz eşleşmesi bozulur, kıyas geçersiz olur),
    (2) permütasyon kimliğe eşit OLMAMALI (yoksa 'karıştırılmış' kol orijinalin
    aynısıdır ve kontrol vacuous geçer)."""
    for seed, blocks in enumerate([[128, 48, 96, 112, 128], [128, 96, 112, 64, 48],
                                   [128, 128, 80, 96, 48], [128, 128, 128, 48, 128]]):
        mis = agg.misassign(blocks, seed)
        assert mis is not None
        assert sorted(mis) == sorted(blocks), "blok çok-kümesi değişti — kapasite eşleşmesi bozuk"
        assert mis != blocks, "permütasyon kimliğe eşit — kontrol vacuous"


def test_misassign_tum_bloklar_esitken_None_DONER():
    """[96]*5 için kimlikten farklı permütasyon YOKTUR; sessizce kimliği döndürmek
    kontrolü vacuous yapardı. None → çağıran o tohumu kontrol dışı raporlar."""
    assert agg.misassign([96, 96, 96, 96, 96], 0) is None
    assert agg.misassign([128], 3) is None


def test_misassign_DETERMINISTIK():
    """Aynı (bloklar, tohum) → aynı permütasyon; koşum tekrarlanabilir olmalı."""
    b = [128, 48, 96, 112, 128]
    assert agg.misassign(b, 7) == agg.misassign(b, 7)


# --- L4: aykırı-tohum (leave-one-out) duyarlılık uyarısı ----------------------
# NEDEN. K1a/L1'de bir karar satırının `excludes_zero` sonucu TEK tohuma bağlı çıktı ve
# bu elle fark edildi. Araca gömüldü; burada İKİ YÖNLÜ çivileniyor — gerçek veride
# TETİKLENDİĞİ *ve* aykırısız veride TETİKLENMEDİĞİ. İkincisi olmadan test vacuous olur
# (her zaman uyaran bir uyarı bilgi taşımaz).
_K1A_ADAPT = [0.2424, 0.3788, 0.3258, 0.3788, 0.1932, 0.3902]
_K1A_FP = [0.4167, 0.3902, 0.3447, 0.4318, 0.1553, 0.4205]      # tohum 4: 0.1553 aykırı
_K1A_FD = [0.3826, 0.4659, 0.3864, 0.4811, 0.3447, 0.3409]
_K1A_FL = [0.3561, 0.3409, 0.3939, 0.3788, 0.3636, 0.4583]


def test_loo_K1a_gercek_verisinde_TETIKLENIYOR():
    """L1'in elle bulduğu sonucun aynısını araç üretmeli: `adaptive − fixed_prune`
    6 tohumda null, ama tohum 4 çıkarılınca 0-DIŞI (Δ = −0.058, CI [−0.118, −0.018])."""
    s = agg.moat_summary(_moat_recs(_K1A_ADAPT, _K1A_FP, _K1A_FL, fd=_K1A_FD))
    loo = s["loo"]["d_prune"]
    assert s["d_prune"]["excl0"] is False                    # 6 tohumda null
    assert loo["flips"] == [4], "tohum-4 duyarlılığı yakalanmıyor (L1'in bulgusu)"
    r = next(r for r in loo["runs"] if r["seed"] == 4)
    assert r["excl0"] is True                                # çıkarılınca 0-DIŞI
    assert abs(r["mean"] - (-0.058)) < 1e-3
    assert abs(r["lo"] - (-0.118)) < 2e-3 and abs(r["hi"] - (-0.018)) < 2e-3
    # ve uyarı metni gerçekten basılıyor
    txt = "\n".join(agg.fmt_loo(loo, "adaptive − fixed_prune"))
    assert "AYKIRI-TOHUM DUYARLI" in txt and "tohum 4" in txt and "0-DIŞI" in txt


def test_loo_LEHIMIZE_ceviren_tohum_da_uyari_uretir():
    """Çevirmenin YÖNÜ önemsizdir. `fixed_discovered − fixed_prune` 6 tohumda null;
    tohum 5 çıkarılınca +0.064 CI [+0.005, +0.132] ile 0-dışına (yani BİZİM LEHİMİZE)
    çeviriyor — bu da uyarı üretmeli (engineering methodology contract md. 4)."""
    s = agg.moat_summary(_moat_recs(_K1A_ADAPT, _K1A_FP, _K1A_FL, fd=_K1A_FD))
    loo = s["loo"]["d_alloc"]
    assert s["d_alloc"]["excl0"] is False and s["scenario"][0] == 1
    assert loo["flips"] == [5]
    r = next(r for r in loo["runs"] if r["seed"] == 5)
    assert r["excl0"] is True and r["mean"] > 0               # lehimize çevirme
    assert 5 in s["loo_flips"]


def test_loo_ARAMA_MALIYETI_satiri_dayanikli():
    """Simetri kontrolü: uyarı her satırda çalmıyor. K1a'nın arama-maliyeti satırı
    (adaptive − fixed_discovered) altı çıkarmanın ALTISINDA da 0-dışı kalır."""
    s = agg.moat_summary(_moat_recs(_K1A_ADAPT, _K1A_FP, _K1A_FL, fd=_K1A_FD))
    loo = s["loo"]["d_disc"]
    assert s["d_disc"]["excl0"] is True
    assert loo["flips"] == [], "dayanıklı satır aykırı-tohum uyarısı üretmemeli"
    assert all(r["excl0"] for r in loo["runs"])
    assert "AYKIRI-TOHUM" not in "\n".join(agg.fmt_loo(loo, "arama maliyeti"))


def test_loo_aykirisiz_veride_TETIKLENMIYOR():
    """VACUITY kapısı: temiz veride hiçbir satır uyarı üretmemeli.
    (a) her tohumda net ve benzer büyüklükte fark → her LOO'da 0-dışı;
    (b) tam simetrik/sıfıra yakın fark → her LOO'da 0-içinde."""
    # (a) sağlam POZİTİF etki
    strong_a = [0.90, 0.91, 0.89, 0.92, 0.90, 0.91]
    strong_b = [0.50, 0.52, 0.48, 0.51, 0.49, 0.50]
    loo = agg.leave_one_out(strong_a, strong_b)
    assert loo["base"]["excl0"] is True and loo["flips"] == []
    # (b) sağlam NULL (farklar simetrik: +d,−d çiftleri → ortalama ~0)
    null_a = [0.50, 0.54, 0.50, 0.54, 0.50, 0.54]
    null_b = [0.54, 0.50, 0.54, 0.50, 0.54, 0.50]
    loo2 = agg.leave_one_out(null_a, null_b)
    assert loo2["base"]["excl0"] is False and loo2["flips"] == []
    # ve tablo düzeyinde de temiz
    s = agg.moat_summary(_moat_recs(strong_a, strong_b, strong_b, fd=strong_b))
    assert s["loo_flips"] == []


def test_loo_kucuk_n_de_ATLANIYOR():
    """n = 2-3'te LOO anlamsızdır (n−1 ≤ 2 → bootstrap CI çöker, sahte çevirme üretir).
    Sessizce yanlış uyarı basmak yerine atlanır ve bu çıktıda yazılır."""
    loo = agg.leave_one_out([0.9, 0.8, 0.7], [0.5, 0.4, 0.3])
    assert loo["skipped"] is True and loo["runs"] == [] and loo["flips"] == []
    assert "LOO atlandı" in "\n".join(agg.fmt_loo(loo, "x"))
    assert agg.leave_one_out([0.9] * 4, [0.5] * 4)["skipped"] is False   # n = 4 koşar


def test_loo_ablation_karar_satirlarinda_da_var():
    """Aynı rapor `ablation_budget` hattında da zorunlu (L4 kabul ölçütü)."""
    recs = [{"seed": i, **{k: _ABL[k][i] for k in _ABL}} for i in range(6)]
    s = agg.ablation_summary(recs)
    assert "loo" in s and "2x2" in s["loo"]
    for k in agg.ABL_KEYS:
        if k != "full":
            assert k in s["loo"] and s["loo"][k]["n_used"] == 6
    assert isinstance(s["loo_flips"], list)


def test_loo_tohum_ETIKETLERI_kayit_sirasindan_gelir():
    """Uyarı "tohum 4" derken JSONL'deki gerçek tohum numarasını söylemeli —
    indeks değil. (Chunk'lı koşumda tohumlar 6..11 olabilir.)"""
    recs = _moat_recs(_K1A_ADAPT, _K1A_FP, _K1A_FL, fd=_K1A_FD)
    for i, r in enumerate(recs):
        r["seed"] = 100 + i                                  # tohumları kaydır
    s = agg.moat_summary(recs)
    assert s["loo"]["d_prune"]["flips"] == [104]             # 4 değil, 104


# --- M2: tohum-İÇİ blok-ortalamalı birleştirme --------------------------------
# NEDEN. Bir tohumun `fixed_prune` blok boyutu türetilmiştir ve ±2 komşusu bambaşka
# doğruluk verir (L2/M1). Karar satırları tek bir blok noktasından okunuyorsa nokta
# tahmini o keyfi seçime bağlıdır. M2 aynı tohumun noktalarını ÖNCE tohum içinde
# ortalar. Bu testler birleştirmenin doğruluğunu ve `load_jsonl`'i BOZMADIĞINI çivi.

def _points(tmp_path, rows):
    p = tmp_path / "pts.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(p)


def _pt(seed, off, acc, arm="prune"):
    return {"seed": seed, "arm": arm, "offset": off, "acc": acc,
            "base_block": 100, "block": 100 + off, "budget": 44299, "pool": 768}


def test_load_jsonl_points_AYNI_TOHUMUN_TUM_NOKTALARINI_tutar(tmp_path):
    """`load_jsonl` burada veriyi yok ederdi (son yazan kazanır); nokta yükleyicisi
    aynı tohumun beş blok noktasını da tutmalı."""
    rows = [_pt(0, o, 0.30 + 0.01 * i) for i, o in enumerate([-4, -2, 0, 2, 4])]
    path = _points(tmp_path, rows)
    assert len(agg.load_jsonl_points(path)) == 5
    assert len(agg.load_jsonl(path)) == 1                    # eski sözleşme DEĞİŞMEDİ


def test_load_jsonl_points_AYNI_UCLU_yeniden_yazilirsa_SONUNCUSU(tmp_path):
    """Yeniden koşum sözleşmesi nokta düzeyinde korunur: (tohum, kol, offset)."""
    path = _points(tmp_path, [_pt(0, 0, 0.10), _pt(0, 2, 0.20), _pt(0, 0, 0.99)])
    recs = agg.load_jsonl_points(path)
    assert len(recs) == 2
    assert [r["acc"] for r in recs if r["offset"] == 0] == [0.99]


def test_load_jsonl_points_KOLLARI_AYIRIR(tmp_path):
    """Aynı tohum + aynı offset, farklı kol → ayrı kayıtlar (çakışmamalı)."""
    path = _points(tmp_path, [_pt(0, 0, 0.10, "prune"), _pt(0, 0, 0.90, "discovered")])
    assert len(agg.load_jsonl_points(path)) == 2
    assert agg.block_average(agg.load_jsonl_points(path), "prune")[0]["acc"] == 0.10
    assert agg.block_average(agg.load_jsonl_points(path), "discovered")[0]["acc"] == 0.90


def test_block_average_ORTALAMA_YAYILIM_MERKEZ_dogru():
    """Elle hesaplanabilir bir örnekle: ortalama, yayılım (max−min) ve merkez (off=0)."""
    recs = [_pt(3, o, a) for o, a in zip([-4, -2, 0, 2, 4],
                                         [0.40, 0.30, 0.10, 0.20, 0.50])]
    ba = agg.block_average(recs, "prune")[3]
    assert abs(ba["acc"] - 0.30) < 1e-12                     # (0.4+0.3+0.1+0.2+0.5)/5
    assert abs(ba["spread"] - 0.40) < 1e-12                  # 0.50 − 0.10
    assert ba["center"] == 0.10                              # offset=0 noktası
    assert ba["n_points"] == 5


def test_merge_block_points_YALNIZ_TURETILMIS_kollari_ortalar():
    """`fixed_prune` blok-ortalamasıyla DEĞİŞİR; `adaptive`/`fixed_large` DEĞİŞMEZ
    (türetilmiş blok boyutları yok) ve bu meta'da açıkça raporlanır."""
    moat = _moat_recs([0.30] * 6, [0.10] * 6, [0.40] * 6, fd=[0.35] * 6)
    pts = [_pt(s, o, 0.10 if o == 0 else 0.50) for s in range(6)
           for o in [-4, -2, 0, 2, 4]]
    out, meta = agg.merge_block_points(moat, pts, arms=("prune",))
    assert meta["averaged"] == ["fixed_prune"]
    assert set(meta["not_averaged"]) == {"adaptive", "fixed_large"}
    for r0, r1 in zip(moat, out):
        assert abs(r1["fixed_prune"] - 0.42) < 1e-12         # (0.1+4×0.5)/5
        assert r1["adaptive"] == r0["adaptive"]              # dokunulmadı
        assert r1["fixed_large"] == r0["fixed_large"]
        assert r1["fixed_discovered"] == r0["fixed_discovered"]
    assert moat[0]["fixed_prune"] == 0.10                    # kaynak kayıt MUTASYONA UĞRAMADI


def test_merge_block_points_EKSIK_TOHUM_varsa_ORTALAMAZ_ve_bildirir():
    """Nokta verisi tüm tohumları kapsamıyorsa o kol sessizce yarım ortalanmaz."""
    moat = _moat_recs([0.30] * 6, [0.10] * 6, [0.40] * 6, fd=[0.35] * 6)
    pts = [_pt(s, o, 0.50) for s in range(4) for o in [-2, 0, 2]]   # tohum 4,5 YOK
    out, meta = agg.merge_block_points(moat, pts, arms=("prune",))
    assert meta["averaged"] == []
    assert meta["skipped"] and meta["skipped"][0][0] == "fixed_prune"
    assert meta["skipped"][0][1] == [4, 5]
    assert [r["fixed_prune"] for r in out] == [0.10] * 6     # değişmedi


def test_merge_block_points_KARAR_SATIRI_elle_hesaplananla_ayni():
    """Birleştirme sonrası Δ, blok-ortalamalı değerlerden elle hesaplananla birebir."""
    ad = [0.30, 0.35, 0.40, 0.25, 0.45, 0.20]
    moat = _moat_recs(ad, [0.10] * 6, [0.40] * 6, fd=[0.35] * 6)
    pts = [_pt(s, o, a) for s in range(6)
           for o, a in zip([-2, 0, 2], [0.20, 0.10, 0.60])]  # tohum başına ort = 0.30
    out, meta = agg.merge_block_points(moat, pts, arms=("prune",))
    s = agg.moat_summary(out)
    elle = sum(a - 0.30 for a in ad) / 6
    assert abs(s["d_prune"]["mean"] - elle) < 1e-9
    assert abs(meta["median_spread"] - 0.50) < 1e-12         # 0.60 − 0.10


def test_blok_ortalama_CIyi_DARALTIR_genisletmez():
    """⚠ Sezginin tersi ve M2'nin en önemli muhasebe kalemi. Tek-noktalı değer
    μ_tohum + ε_konfig taşır; k nokta ortalanınca konfigürasyon varyansı k'ya bölünür
    → tohumlar-arası yayılım KÜÇÜLÜR, CI DARALIR. Yani blok-ortalamanın düzelttiği
    şey CI genişliği değil NOKTA TAHMİNİdir; ve bir satırın null → 0-dışı dönmesi
    'kanıt güçlendi' diye okunamaz (engineering methodology contract md. 4)."""
    mu = [0.30, 0.34, 0.38, 0.26, 0.42, 0.22]                # tohum etkisi
    eps = [+0.20, -0.18, +0.16, -0.22, +0.19, -0.17]         # tek noktanın çekilişi
    moat_tek = _moat_recs([0.35] * 6, [m + e for m, e in zip(mu, eps)],
                          [0.40] * 6, fd=[0.35] * 6)
    # blok noktaları μ etrafında simetrik → tohum içi ortalama tam μ
    pts = [_pt(s, o, mu[s] + d) for s in range(6)
           for o, d in zip([-2, 0, 2], [+0.20, eps[s], -0.20 - eps[s]])]
    out, _m = agg.merge_block_points(moat_tek, pts, arms=("prune",))
    tek = agg.moat_summary(moat_tek)["d_prune"]
    ort = agg.moat_summary(out)["d_prune"]
    assert (ort["hi"] - ort["lo"]) < (tek["hi"] - tek["lo"])


def test_print_block_averaged_YAN_YANA_rapor_uretir(capsys):
    """Rapor yolu: tek-nokta ve blok-ortalamalı satırlar YAN YANA basılmalı, ortalanan
    ve ORTALANMAYAN kollar açıkça yazılmalı (asimetri gizlenmemeli)."""
    moat = _moat_recs([0.30] * 6, [0.10] * 6, [0.40] * 6, fd=[0.35] * 6)
    pts = [_pt(s, o, 0.20 + 0.05 * i) for s in range(6)
           for i, o in enumerate([-2, 0, 2])]
    out = agg.print_block_averaged(moat, pts, arms=("prune",))
    txt = capsys.readouterr().out
    assert "ORTALANMAYAN" in txt and "adaptive" in txt
    assert "ARAMA MALİYETİ" in txt and "TAHSİS KALİTESİ" in txt
    assert "CI genişliği" in txt
    assert set(out) == {"base", "avg", "meta"}
    assert out["meta"]["averaged"] == ["fixed_prune"]
