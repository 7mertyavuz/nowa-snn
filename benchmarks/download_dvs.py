r"""
DVSGesture sağlam indirici — figshare, tonic'in urllib'ini 403'lüyor; bu script
`requests` ile (tarayıcı User-Agent + yönlendirme takibi + akışlı indirme + ilerleme)
indirir, sonra .tar.gz'leri çıkarır. tonic'e gerek YOK.

Veriyi OneDrive dışına koymak için DVS_DIR ayarla (2GB buluta senklenmesin):
    $env:DVS_DIR = "C:\dvsdata"
    pip install requests            # yoksa
    python download_dvs.py

Sonuç: <DVS_DIR>/DVSGesture/ibmGestureTrain|Test/<userXX_...>/<label>.npy
Ardından:  python train_dvs_gpu.py
"""
import os
import sys
import tarfile
import _console_utf8  # noqa: F401  (cp1254 konsol guard'i)

DVS_DIR = os.environ.get("DVS_DIR",
                         os.path.join(os.path.dirname(__file__), "..", "data"))
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
FILES = [
    ("https://figshare.com/ndownloader/files/38022171", "ibmGestureTrain.tar.gz"),
    ("https://figshare.com/ndownloader/files/38020584", "ibmGestureTest.tar.gz"),
]


def download(url, path):
    import requests
    sess = requests.Session()
    sess.headers.update({
        "User-Agent": UA,
        "Accept": "*/*",
        "Referer": "https://figshare.com/",
    })
    sess.get("https://figshare.com/", timeout=30)      # çerez ısıt
    with sess.get(url, stream=True, allow_redirects=True, timeout=120) as r:
        print(f"    [tanı] status={r.status_code} son_url={r.url[:70]}... "
              f"tip={r.headers.get('content-type','?')} "
              f"boyut={r.headers.get('content-length','?')}")
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):     # 1 MB
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done / total * 100
                    sys.stdout.write(f"\r  {os.path.basename(path)}: "
                                     f"{done/1e6:.0f}/{total/1e6:.0f} MB ({pct:.0f}%)")
                    sys.stdout.flush()
        sys.stdout.write("\n")
    sz = os.path.getsize(path)
    if sz < 1_000_000:                                 # <1MB → dosya değil (HTML/boş)
        with open(path, "rb") as f:
            head = f.read(300)
        raise RuntimeError(
            f"İndirilen dosya çok küçük ({sz} bayt) — figshare dosya yerine sayfa/boş "
            f"döndürdü. İlk baytlar: {head[:200]!r}\n"
            f"→ Bu URL'yi TARAYICIDA aç, inen .tar.gz'yi elle çıkar:\n    {url}")


def main():
    try:
        import requests  # noqa: F401
    except ImportError:
        print("requests yok → önce:  pip install requests")
        sys.exit(1)
    dest = os.path.join(DVS_DIR, "DVSGesture")
    os.makedirs(dest, exist_ok=True)
    print(f"DVSGesture → {dest}")
    for url, name in FILES:
        path = os.path.join(dest, name)
        extracted = os.path.join(dest, name.replace(".tar.gz", ""))
        if os.path.isdir(extracted) and os.listdir(extracted):
            print(f"  {name}: zaten çıkarılmış, atlanıyor")
            continue
        if not (os.path.exists(path) and os.path.getsize(path) > 10_000_000):
            print(f"indiriliyor: {url}")
            download(url, path)
        print(f"  çıkarılıyor: {name}")
        with tarfile.open(path) as t:
            t.extractall(dest)
        try:
            os.remove(path)                            # arşivi sil (yer aç)
        except OSError:
            pass
    # doğrula
    tr = os.path.join(dest, "ibmGestureTrain")
    n = sum(len(files) for _, _, files in os.walk(tr)) if os.path.isdir(tr) else 0
    print(f"\nBitti. ibmGestureTrain altında {n} dosya. Artık: python train_dvs_gpu.py")


if __name__ == "__main__":
    main()
