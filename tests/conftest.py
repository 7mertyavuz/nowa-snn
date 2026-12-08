"""
pytest ortak yapılandırması — NOW-A birim testleri.

Test edilen modüller (encoder.py, eprop.py, core.py) proje KÖKÜNDE duruyor.
Bu conftest, kökü sys.path'e ekleyerek testlerin `import encoder` / `import core`
diyebilmesini sağlar (paketleme/pip-install şartı olmadan). pytest, test
oturumunun başında bu dosyayı otomatik yükler.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
