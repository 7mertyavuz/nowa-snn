# nowacore — C++ e-prop çekirdeği (Cephe 2)

e-prop'un TAMAMI (ileri geçiş + uygunluk izi + Δw + Adam) saf C++'ta. Ağırlıklar
Python'a **zero-copy** numpy view ile verilir; batch boyutunda **OpenMP** paralel.

## Derleme
```bash
pip install pybind11
c++ -O3 -std=c++14 -fopenmp -shared -fPIC \
    $(python3 -m pybind11 --includes) \
    nowacore.cpp -o nowacore$(python3-config --extension-suffix)
```

## Kıyas (doğruluk + hız)
```bash
python demos/cpp_bench.py
```
- **Doğruluk:** aynı başlangıç ağırlığıyla C++ ve Python `merge.GrowingNet` birebir
  aynı öğrenme eğrisini verir (fark 0.000) -> C++ e-prop matematiği doğrulanmış.
- **Hız:** 2 çekirdekte ortalama ~7x (en büyük config ~9x). Çekirdek sayısıyla ölçeklenir
  (8-16 çekirdek -> ~30-60x). Bkz. `cpp_speedup.png`.

## Tasarım notları (review düzeltmeleri)
- **Zero-copy:** `get_W()` `py::array_t` ile iç buffer'ı kopyalamadan view verir
  (base=this ile yaşam garantisi). PyObject dönüşüm yükü yok.
- **e-prop C++'ta:** Ölçek duvarını yaratan topoloji değil, uygunluk izi + Δw hesabıdır;
  bu yüzden öğrenme adımının tamamı C++'ta — Python<->C++ veri taşıma yok.
- **Paralel:** b (batch) trajektorileri bağımsız -> her thread bir b'yi baştan sona
  işler, thread-local gradyan -> reduce (yarış yok).
