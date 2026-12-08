"""O2 — arama takvimi (`SearchPlan`) sözleşme kapısı (2026-07-27).

NEDEN. Arama payı (J2: bütçenin %69,8'i) bu depodaki tek **sayımla** elde edilen
karar metriğidir — arena çözünürlüğünden (M1: σ_konfig 0.061 > σ_tohum 0.036)
bağımsızdır. O yüzden onu üreten takvim de **sayımla** çivilenmeli: her strateji
için karar okuması sayısı ve ulaşılan kapasite deterministik olmalı, ve
`baseline` **bit-eş** korunmalı (geçmiş sayılar aynı komutla üretilebilsin).

Bu test model/veri/GPU'ya dokunmaz: `SearchPlan` saf bir adım takvimidir. Büyüme
döngüsünün kendisi burada birebir simüle edilir (plato ölçütü dahil), böylece
"okuma sayısı" iddiası deneye koşmadan doğrulanabilir.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import run_dvs_moat as R  # noqa: E402

BLOCK, CAP = 16, 128


def simulate(strategy, gains, prev_grown=0, first_task=True, patience=2, min_gain=0.02,
             blind_target=None):
    """`run_adaptive`'in büyüme döngüsünün SAF kopyası (eğitim/okuma yerine
    verilen `gains` dizisi kullanılır). Döndürür: (grown, okuma sayısı, adımlar).

    `gains[i]` = i'inci okumanın (yumuşatılmamış) train_acc değeri. Döngüde EMA
    yok — bu test takvimi sınar, sinyal işlemeyi değil (o H1b'nin kapısı).

    P2: `blind_target` verilirse (kör takvim) döngü ne okur ne plato ölçütü
    değerlendirir; yalnız hedefe kadar büyür. Adım dizisi (`steps`) yine kaydedilir
    → karar veren yolla BİREBİR karşılaştırılabilir."""
    plan = R.SearchPlan(strategy, BLOCK, CAP, prev_grown=prev_grown, first_task=first_task,
                        blind_target=blind_target)
    grown, reads, steps = 0, 0, []
    if plan.warm:
        grown += plan.warm
        steps.append(("warm", plan.warm))
    best, since = -1.0, 0
    while grown < plan.limit:
        k = plan.next_size(grown)
        if k <= 0:
            break
        grown += k
        steps.append(("read", k))
        if plan.blind:
            continue                               # P2: ne okuma ne plato ölçütü
        ta = gains[reads] if reads < len(gains) else gains[-1]
        reads += 1
        plan.after_read()
        if ta > best + min_gain:
            best, since = ta, 0
        else:
            since += 1
            if since >= patience:
                if plan.refine():
                    since = 0
                    continue
                break
    return grown, reads, steps


# ---------------------------------------------------------------- 1. geriye uyum
def test_baseline_is_unchanged():
    """Sözleşme 1: `baseline` sıcak sıçrama YAPMAZ ve adımı hep 16'dır →
    mevcut (J2/K1a/L3/M1/M2) sayıları üreten kod yolu bit-eş kalır."""
    plan = R.SearchPlan("baseline", BLOCK, CAP, prev_grown=96, first_task=False)
    assert plan.warm == 0
    assert all(plan.next_size(g) == BLOCK for g in range(0, CAP, BLOCK))
    assert plan.refine() is False                  # ince faz yok
    plan.after_read()
    assert plan.next_size(0) == BLOCK              # adım büyümez

    # hiç plato olmayan senaryo → tavana 8 okumada varır (eski davranış)
    grown, reads, _ = simulate("baseline", [0.1 * i for i in range(1, 20)])
    assert (grown, reads) == (CAP, CAP // BLOCK)


def test_baseline_stops_on_plateau():
    """Plato ölçütü takvimden BAĞIMSIZ çalışmaya devam eder (patience=2)."""
    grown, reads, _ = simulate("baseline", [0.5, 0.5, 0.5])
    assert (grown, reads) == (3 * BLOCK, 3)        # 1. okuma kazanç, 2-3. platodur


# --------------------------------------------------------- 2. okuma sayısı düşüyor
@pytest.mark.parametrize("strategy,max_reads", [
    ("s1_coarse", 2),      # kaba 64 → tavana 2 okumada
    ("s2_exp", 4),         # 16, 32, 64, 16(kalan) → O(log n)
])
def test_coarse_and_exp_cut_reads(strategy, max_reads):
    """Sözleşme 2 (BİRİNCİL METRİK): plato hiç tetiklenmese bile — yani en pahalı
    durumda — kaba/üstel takvim tavana `baseline`'dan AZ okumayla ulaşır."""
    gains = [0.1 * i for i in range(1, 20)]        # her okuma kazanç → hiç durma yok
    grown, reads, _ = simulate(strategy, gains)
    assert grown == CAP
    assert reads == max_reads < CAP // BLOCK


def test_exponential_step_sequence():
    """s2 adım dizisi 16, 32, 64, kalan(16) — kümülatif 16, 48, 112, 128."""
    _g, _r, steps = simulate("s2_exp", [0.1 * i for i in range(1, 20)])
    assert [k for tag, k in steps if tag == "read"] == [16, 32, 64, 16]


# ------------------------------------------------------------- 3. sıcak başlangıç
def test_warm_start_skips_reads():
    """Sözleşme 3 (S3): görev t, t−1'in kapasitesine OKUMASIZ sıçrar → AYNI
    kapasiteye çok daha az karar okumasıyla varır. (Gerçek koşumda bulunan
    kapasite 80–128 mertebesinde, yani baseline 5–8 okuma harcıyor.)"""
    gains = [0.1 * i for i in range(1, 7)] + [0.6] * 6     # 6 kazanç, sonra plato
    base_g, base_r, _ = simulate("baseline", gains)
    warm_g, warm_r, steps = simulate("s3_warm", gains, prev_grown=96, first_task=False)
    assert steps[0] == ("warm", 96)
    assert (base_g, base_r) == (CAP, 8)            # baseline: tavana 8 okumada
    assert (warm_g, warm_r) == (CAP, 2)            # sıcak: AYNI kapasite, 2 okuma
    # görev 0'da sıcak başlangıç YOKtur (masraf ilk görevde bir kez ödenir — O4)
    assert R.SearchPlan("s3_warm", BLOCK, CAP, prev_grown=96, first_task=True).warm == 0


def test_warm_start_ratchets_capacity_up():
    """⚠ S3'ün BEDELİ: sıcak başlangıç bulunan kapasiteyi MONOTON yukarı iter —
    baseline erken platoda 48'de dururken s3 aynı sinyalle 112'de durur. Bu yüzden
    O2 tablosunda 'arama payı' ile 'bulunan kapasite' YAN YANA raporlanır."""
    gains = [0.9, 0.9, 0.9]                        # 1. okuma kazanç, 2-3. plato
    assert simulate("baseline", gains)[0] == 3 * BLOCK
    assert simulate("s3_warm", gains, prev_grown=64, first_task=False)[0] == 64 + 3 * BLOCK


def test_warm_start_is_capped():
    """Sıcak sıçrama tavanı aşamaz; aşarsa okuma sayısı 0'a düşer (döngüye girmez)."""
    grown, reads, _ = simulate("s3_warm", [0.9], prev_grown=999, first_task=False)
    assert (grown, reads) == (CAP, 0)


def test_combo_warm_plus_coarse():
    """s3_s1: sıcak sıçrama + kalanı kaba adımla → en az okuma."""
    grown, reads, steps = simulate("s3_s1", [0.1 * i for i in range(1, 20)],
                                   prev_grown=48, first_task=False)
    assert steps[0] == ("warm", 48)
    assert [k for tag, k in steps if tag == "read"] == [64, 16]   # 48+64=112, kalan 16
    assert (grown, reads) == (CAP, 2)


# ------------------------------------------------------------------ 4. ince faz
def test_coarse_refines_once_when_room_remains():
    """s1'in ince fazı YALNIZ tavana yer kalmışken anlamlıdır. cap=128/kaba=64
    arenasında yer kalmaz (dejenerasyon, EVIDENCE'ta raporlanır); daha büyük bir
    tavanla ince faz çalışır ve BİR KEZ tetiklenir."""
    plan = R.SearchPlan("s1_coarse", BLOCK, 256, prev_grown=0, first_task=True)
    assert plan.next_size(0) == R.COARSE_BLOCK
    assert plan.refine() is True                   # kaba → ince
    assert plan.next_size(0) == BLOCK
    assert plan.refine() is False                  # ikinci kez inilmez


def test_unknown_strategy_raises():
    """Yazım hatası sessizce `baseline`'a düşmemeli — deney etiketi yalan olur."""
    with pytest.raises(ValueError):
        R.SearchPlan("s9_typo", BLOCK, CAP)


# ============================================================ 5. P2 — KÖR TAKVİM
# `s5_blind_*`: büyüme var, KARAR yok. Sözleşme: (a) hiç okuma yapılmaz, (b) durma
# noktası veriden bağımsızdır, (c) hedefe verilen sinyal ne olursa olsun ulaşılır.

@pytest.mark.parametrize("strategy", ["s5_blind_matched", "s5_blind_fixed"])
def test_blind_makes_zero_reads(strategy):
    """Sözleşme (BİRİNCİL METRİK): kör takvimde karar okuması SIFIRdır — sinyal
    sürekli plato bile olsa döngü hedefe kadar büyür."""
    grown, reads, steps = simulate(strategy, [0.5, 0.5, 0.5, 0.5], blind_target=80)
    assert reads == 0
    assert grown == 80
    assert [k for tag, k in steps] == [16, 16, 16, 16, 16]


def test_blind_ignores_signal_completely():
    """Aynı hedef, TAMAMEN farklı iki sinyal → aynı yörünge. 'Karar yok' iddiası
    ancak böyle çivilenir (sinyal parametresi sonucu HİÇ etkilememeli)."""
    a = simulate("s5_blind_fixed", [0.0] * 9, blind_target=112)
    b = simulate("s5_blind_fixed", [0.9] * 9, blind_target=112)
    assert a == b == (112, 0, [("read", 16)] * 7)


def test_blind_target_is_capped_by_grow_cap():
    """Hedef tavanı aşarsa GROW_CAP'e kırpılır (havuz muhasebesi bozulmasın)."""
    grown, reads, _ = simulate("s5_blind_fixed", [0.5], blind_target=999)
    assert (grown, reads) == (CAP, 0)


def test_blind_target_contract_is_two_way():
    """Kör strateji hedefsiz, karar veren strateji hedefli kurulamaz — yanlış
    eşleştirme sessizce BAŞKA bir deney koşturur."""
    with pytest.raises(ValueError):
        R.SearchPlan("s5_blind_fixed", BLOCK, CAP)                    # hedef yok
    with pytest.raises(ValueError):
        R.SearchPlan("baseline", BLOCK, CAP, blind_target=64)         # hedef fazla


def test_blind_matched_reproduces_the_deciding_run_exactly():
    """⭐ P2'nin ÖLÇTÜĞÜ OLGU. Karar okuması `learn=False`'tur → ne bütçe ne RNG
    tüketir. Bu yüzden kör takvime karar veren koşumun BULDUĞU kapasite verilirse
    üretilen adım dizisi BİREBİR aynıdır: karar bedavadır, yalnız DURMA NOKTASINI
    belirler. `s5_blind_matched` bu nedenle vacuous bir kontroldür ve P2'nin
    bilgi taşıyan kolu `s5_blind_fixed`'tir (engineering methodology contract md. 10 deseni:
    kontrol kimliğe eşitse kontrol boştur)."""
    gains = [0.9, 0.9, 0.9]                        # 1. okuma kazanç, 2-3. plato
    g_dec, r_dec, steps_dec = simulate("baseline", gains)
    g_bl, r_bl, steps_bl = simulate("s5_blind_matched", gains, blind_target=g_dec)
    assert (g_dec, r_dec) == (3 * BLOCK, 3)
    assert (g_bl, r_bl) == (3 * BLOCK, 0)          # aynı kapasite, SIFIR okuma
    assert steps_bl == steps_dec                   # aynı büyüme adımları → aynı yörünge


# ------------------------------------------------ 6. kör takvim girdi doğrulaması
def test_parse_blocks_validates_loudly():
    """Yanlış uzunluk/aralık sessizce kabul edilirse başka bir deney koşulur."""
    assert R.parse_blocks("80,112,64,48,48", 5, 128, "t") == [80, 112, 64, 48, 48]
    assert R.parse_blocks(" 80 , 112 ,64,48,48", 5, 128, "t") == [80, 112, 64, 48, 48]
    for bad in ("80,112,64,48", "80,112,64,48,48,16", "80,x,64,48,48",
                "80,112,64,48,200", "80,112,64,48,-1"):
        with pytest.raises(ValueError):
            R.parse_blocks(bad, 5, 128, "t")


def test_blind_blocks_for_requires_source(monkeypatch):
    """Kör strateji seçilip kaynak verilmezse LOUD hata (sessiz varsayılan yok)."""
    monkeypatch.setattr(R, "SEARCH_STRATEGY", "s5_blind_fixed")
    monkeypatch.setattr(R, "BLIND_BLOCKS", "")
    with pytest.raises(ValueError):
        R.blind_blocks_for(0)
    monkeypatch.setattr(R, "SEARCH_STRATEGY", "s5_blind_matched")
    monkeypatch.setattr(R, "BLIND_FROM", "")
    with pytest.raises(ValueError):
        R.blind_blocks_for(0)
    monkeypatch.setattr(R, "SEARCH_STRATEGY", "baseline")
    assert R.blind_blocks_for(0) is None           # karar veren yol DOKUNULMAZ


def test_blind_matched_reads_per_seed_schedule(tmp_path, monkeypatch):
    """`--blind-from`: her tohum KENDİ kaydından takvim alır (tohum karışması,
    'eşleşmeli' kontrolü sessizce yanlış-eşleşmeli yapardı)."""
    p = tmp_path / "src.jsonl"
    p.write_text('{"seed": 0, "discovered_blocks": [16, 32, 48, 64, 80]}\n'
                 '{"seed": 3, "discovered_blocks": [128, 16, 16, 16, 16]}\n',
                 encoding="utf-8")
    monkeypatch.setattr(R, "SEARCH_STRATEGY", "s5_blind_matched")
    monkeypatch.setattr(R, "BLIND_FROM", str(p))
    # ⚠ `tests/test_search_budget.py` modül seviyesinde NOWA_GROW_CAP=32 yazıyor ve
    # bu, aynı oturumdaki diğer modüllere SIZAR → tavanı burada açıkça sabitle.
    monkeypatch.setattr(R, "GROW_CAP", CAP)
    assert R.blind_blocks_for(0) == [16, 32, 48, 64, 80]
    assert R.blind_blocks_for(3) == [128, 16, 16, 16, 16]
    with pytest.raises(ValueError):
        R.blind_blocks_for(7)                      # kayıtsız tohum → LOUD
