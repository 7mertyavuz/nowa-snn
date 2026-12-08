"""
reproduce.py — E4a (geliştirme turu): tek komut, tüm preprint iddialarının kaynağı.

Her satırın kaynağı (script + koşum-modu) BENCHMARKS.md'deki karşılık gelen bölümdür.
CPU-only adımlar (gate testleri, deterministik teşhisler, BENCHMARKS-sayılarından figür
üretimi) HER ZAMAN çalışır. GPU + gerçek-veri gerektiren adımlar (`--gpu` bayrağı) yalnız
cupy VE gerçek DVS/SHD bulunursa çalışır — yoksa SKIP (sahte sayı ASLA basılmaz).

Çıktı: PASS/SKIP/FAIL özet tablosu + toplam süre. Herhangi bir FAIL varsa çıkış kodu 1.

Çalıştır:
    python reproduce.py            # yalnız CPU gate'leri + figürler (~1 dk)
    python reproduce.py --gpu      # + gerçek DVS/SHD GPU koşumları (dakikalarca — H1/G-serisi)
"""
import os
import subprocess
import sys
import time

import _console_utf8  # noqa: F401  (import-yan-etkisi: Windows utf-8 konsol)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def _gpu_data_available():
    try:
        import cupy  # noqa: F401
    except Exception:
        return False, "cupy yok"
    dvs_dir = os.environ.get("DVS_DIR", os.path.join(ROOT, "data"))
    if not os.path.isdir(os.path.join(dvs_dir, "DVSGesture")):
        return False, f"gerçek DVS yok ({dvs_dir}/DVSGesture)"
    return True, "GPU + gerçek DVS bulundu"


STEPS = [
    # (ad, çalışma-dizini, komut(argv listesi), gpu_gerekli, kaynak(BENCHMARKS.md bölümü))
    ("core.py omurga self-test", ROOT, [sys.executable, "core.py"], False,
     "core.py::_self_test (genesis/apoptoz, hayalet-bağsız, Dale clamp)"),
    ("e-prop gradyan-özdeşliği (tests_equiv)", HERE, [sys.executable, "tests_equiv.py"], False,
     "M1 — iki-geçiş e-prop == referans gradyan"),
    ("yerellik sertifikası — replay-free izolasyon", HERE,
     [sys.executable, "test_locality_certificate.py"], False,
     "RegionSNN bit-düzeyi izolasyon"),
    ("yerellik sertifikası — grow+ER bit-izolasyon", HERE,
     [sys.executable, "test_grow_er_isolation.py"], False,
     "grow/apoptoz bit-aynı eski bölge"),
    ("LIF↔SSM köprü özdeşlikleri (test_ssm_bridge)", HERE,
     [sys.executable, "test_ssm_bridge.py"], False,
     "docs/ssm_bridge.md — B (T1-T4, TÜMÜ PASS)"),
    ("BPTT-yok kapısı (test_bptt_gate, AST)", HERE, [sys.executable, "test_bptt_gate.py"], False,
     "E4b — yerel-kural modüllerinde autodiff/backward() sızıntısı yok"),
    ("naif-BPTT çöküş teşhisi (bptt_diagnosis)", os.path.join(ROOT, "research", "negative"),
     [sys.executable, "bptt_diagnosis.py"], False,
     "BENCHMARKS.md A — gain@T=200 SSM 8.6e-2 vs BPTT 1.2e-5/patlar(ρ=1.007)"),
    ("smoke — apoptoz demo", ROOT, [sys.executable, "apoptosis_demo.py"], False, "fig4_apoptosis kaynağı"),
    ("smoke — homeostaz demo", ROOT, [sys.executable, "homeostasis_demo.py"], False, "homeostasis_demo.py"),
    ("smoke — merge demo", ROOT, [sys.executable, "merge.py"], False, "merge.py"),
    ("preprint figürleri (make_figures, BENCHMARKS-sayılarından)", HERE,
     [sys.executable, "make_figures.py"], False,
     "fig1-5 + fig_bptt_gradient + fig_locality_spectrum"),
    ("B2 ablasyon matrisi (ablation_matrix, canlı homeostaz + atıf)", HERE,
     [sys.executable, "ablation_matrix.py"], False,
     "BENCHMARKS B2 — mekanizma AÇIK/KAPALI katkı tablosu (grow/apoptoz/homeostaz/SSM/G4/seçici-Δ)"),
    ("İHA gerçek-zaman KPI (realtime_kpi, gecikme/jitter/O-iddiası)", HERE,
     [sys.executable, "realtime_kpi.py", "1500"], False,
     "BENCHMARKS C2 — kontrol-döngüsü gecikme profili + grow O(1)/apoptoz O(nnz) doğrulaması"),
    ("donanım enerji+gecikme tahmini (hardware_estimate, Loihi2/Akida)", HERE,
     [sys.executable, "hardware_estimate.py"], False,
     "BENCHMARKS E — ölçülü SynOps → nöromorfik donanım enerji/gecikme tahmini (aralıklı)"),
    ("çok-bölge ölçek testi (run_scale_test, 10/20/50 bölge = 100 sınıfa kadar)", HERE,
     [sys.executable, "run_scale_test.py", "10", "20", "50"], False,
     "BENCHMARKS E2-ölçek — routing zarif düşüş + bellek/gecikme ~lineer + sertifika ✓ tüm ölçeklerde"),
    ("istatistik yardımcıları self-test (stats.py: bootstrap CI + Wilcoxon + MWU)", HERE,
     [sys.executable, "stats.py"], False,
     "BENCHMARKS — saf-NumPy bootstrap %95 CI / kesin Wilcoxon (scipy'ye karşı doğrulandı) / Mann-Whitney"),
    # ---- GPU + gerçek-veri gerektiren adımlar (H1 serisi + Part1 G-serisi) ----
    ("H1a — G1 DVS girdi-temsili ablasyonu (dvs_encode)", HERE,
     [sys.executable, "dvs_encode.py"], True, "G1 — raw/patch/ovlp/time-surface + spike-oranı"),
    ("H1b — G2 enerji-doğruluk Pareto (run_energy_pareto)", HERE,
     [sys.executable, "run_energy_pareto.py"], True,
     "G2 top-k Pareto + naif-LN-kaldırma referans-noktası"),
    ("H1c — MSP/energy vs NOW-A router'ları (run_ood_baselines_ssm)", HERE,
     [sys.executable, "run_ood_baselines_ssm.py", "both"], True,
     "Görev 2 (MNIST) karşılığı — RegionSSM/DVS+SHD"),
]


def _run(name, cwd, cmd, requires_gpu, source, gpu_ok, gpu_reason, timeout=1800):
    if requires_gpu and not gpu_ok:
        return "SKIP", 0.0, gpu_reason
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if not requires_gpu:
        env["NOWA_GPU"] = "0"
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return "FAIL", time.time() - t0, f"zaman-aşımı ({timeout}s)"
    dt = time.time() - t0
    if p.returncode != 0:
        tail = "\n".join((p.stdout or "").splitlines()[-15:] + (p.stderr or "").splitlines()[-15:])
        return "FAIL", dt, f"exit={p.returncode}\n{tail}"
    return "PASS", dt, ""


def main():
    do_gpu = "--gpu" in sys.argv
    gpu_ok, gpu_reason = (_gpu_data_available() if do_gpu else (False, "--gpu verilmedi"))
    print("=" * 78)
    print("reproduce.py — geliştirme planı tüm iddiaların tek-komut kaynağı")
    print(f"GPU/veri modu: {'AÇIK — ' + gpu_reason if do_gpu else gpu_reason}")
    print("=" * 78)

    results = []
    t_all = time.time()
    for name, cwd, cmd, requires_gpu, source in STEPS:
        print(f"\n>>> {name}" + ("  [GPU/veri]" if requires_gpu else "  [CPU]"), flush=True)
        status, dt, detail = _run(name, cwd, cmd, requires_gpu, source, gpu_ok, gpu_reason)
        results.append((name, status, dt, source, detail))
        tag = {"PASS": "✓", "SKIP": "—", "FAIL": "✗"}[status]
        print(f"    [{status}] {tag} ({dt:.1f}s)" + (f"\n{detail}" if status == "FAIL" else
              (f"  ({detail})" if status == "SKIP" else "")), flush=True)

    print("\n" + "=" * 78)
    print(f"{'adım':<52}{'durum':>7}{'süre':>9}")
    print("-" * 78)
    for name, status, dt, source, _ in results:
        print(f"{name:<52}{status:>7}{dt:>8.1f}s")
    n_pass = sum(1 for r in results if r[1] == "PASS")
    n_skip = sum(1 for r in results if r[1] == "SKIP")
    n_fail = sum(1 for r in results if r[1] == "FAIL")
    print("-" * 78)
    print(f"PASS={n_pass}  SKIP={n_skip}  FAIL={n_fail}  toplam-süre={time.time()-t_all:.0f}s")
    print("=" * 78)
    if n_fail:
        print("\nFAIL detayları:")
        for name, status, dt, source, detail in results:
            if status == "FAIL":
                print(f"\n--- {name} ({source}) ---\n{detail}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
