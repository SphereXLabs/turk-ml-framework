"""evler.csv ve meyveler.csv dosyalarını üretir (yapay veri; gerçek ilan ya da ölçüm değildir).

Kullanım: python examples/veri/tablo_uret.py
Aynı tohumla her zaman aynı dosyalar çıkar.
"""

import csv
import random
from pathlib import Path

KLASOR = Path(__file__).resolve().parent


def evler(uretec, adet=400):
    for _ in range(adet):
        metrekare = round(uretec.uniform(45, 220))
        oda = max(1, min(6, round(metrekare / 35 + uretec.gauss(0, 0.6))))
        yas = uretec.randint(0, 45)
        kat = uretec.randint(0, 12)
        merkez = round(uretec.uniform(0.5, 30), 1)
        # Fiyat (TL): metrekare fiyatı merkezden uzaklaştıkça ve bina yaşlandıkça düşer
        birim = 62000 * (1 - 0.018 * merkez) * (1 - 0.007 * yas)
        fiyat = metrekare * birim + oda * 120000 + kat * 15000
        fiyat *= 1 + uretec.gauss(0, 0.06)
        # Bazı ilanlarda bina yaşı ya da kat yazmaz
        if uretec.random() < 0.05:
            yas = ""
        if uretec.random() < 0.03:
            kat = ""
        yield [metrekare, oda, yas, kat, merkez, round(fiyat / 1000) * 1000]


def meyveler(uretec, adet=180):
    # Tür: (ağırlık gr, çap cm, renk tonu: 0 yeşil, 1 turuncu)
    turler = {"elma": (165, 7.4, 0.25), "portakal": (190, 7.8, 0.9), "limon": (95, 5.6, 0.5)}
    for i in range(adet):
        ad = list(turler)[i % 3]
        agirlik, cap, renk = turler[ad]
        yield [
            round(uretec.gauss(agirlik, 25)),
            round(uretec.gauss(cap, 0.7), 1),
            round(min(1, max(0, uretec.gauss(renk, 0.2))), 2),
            ad,
        ]


def yaz(ad, baslik, satirlar):
    with open(KLASOR / ad, "w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya, lineterminator="\n")
        yazici.writerow(baslik)
        yazici.writerows(satirlar)


if __name__ == "__main__":
    yaz(
        "evler.csv",
        ["metrekare", "oda", "bina_yasi", "kat", "merkeze_km", "fiyat"],
        evler(random.Random(7)),
    )
    yaz(
        "meyveler.csv",
        ["agirlik", "cap", "renk", "tur"],
        meyveler(random.Random(7)),
    )
