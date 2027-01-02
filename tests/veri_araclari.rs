//! Ölçekleme, yazılı sınıf adları, boş hücreler, ölçütler ve `m = yukle(...)`.

use turk::betik::{calistir, BetikOlay};
use turk::dil::TurkDil;

static SIRA: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn dene(kaynak: &str, kontrol: bool) -> Result<Vec<String>, String> {
    let _sira = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let mut dil = TurkDil::new();
    let mut cikti = Vec::new();
    calistir(&mut dil, kaynak, kontrol, &mut |olay| {
        if let BetikOlay::Yazdir(m) = olay {
            cikti.push(m.to_string());
        }
    })
    .map_err(|e| e.to_string())?;
    Ok(cikti)
}

/// Çalışan betik denetimden de geçmeli.
fn kos(kaynak: &str) -> Vec<String> {
    turk::betik::anlamsal_denetle(kaynak, None).unwrap();
    dene(kaynak, true).unwrap_or_else(|e| panic!("denetim: {e}\n{kaynak}"));
    dene(kaynak, false).unwrap_or_else(|e| panic!("{e}\n{kaynak}"))
}

/// Denetim ve çalıştırma aynı hatayı verir.
fn hata(kaynak: &str) -> String {
    let d = dene(kaynak, true).unwrap_err();
    let c = dene(kaynak, false).unwrap_err();
    assert_eq!(d, c, "denetim ile çalıştırma farklı");
    c
}

struct Klasor(tempfile::TempDir);

impl Klasor {
    fn yeni() -> Self {
        Self(tempfile::tempdir().unwrap())
    }
    fn yol(&self, ad: &str) -> String {
        self.0.path().join(ad).to_str().unwrap().replace('\\', "/")
    }
    fn yaz(&self, ad: &str, icerik: &str) -> String {
        std::fs::write(self.0.path().join(ad), icerik).unwrap();
        self.yol(ad)
    }
}

fn sayi(s: &str) -> f64 {
    s.trim()
        .parse()
        .unwrap_or_else(|_| panic!("sayı değil: {s}"))
}

/// fiyat = 1000·m2 − 5000·yas + 50000
fn evler(k: &Klasor) -> String {
    let mut s = String::from("m2,yas,fiyat\n");
    for i in 0..60 {
        let (m2, yas) = (50 + (i * 37) % 150, (i * 7) % 40);
        s.push_str(&format!("{m2},{yas},{}\n", 1000 * m2 - 5000 * yas + 50000));
    }
    k.yaz("ev.csv", &s)
}

const EV_MODELI: &str = "m = Model(Katman.Giris(2), Katman.Yogun(1))\n\
    m.derle(Adam(0.05), kayip=\"mse\")\n";

#[test]
fn olcekli_model_gercek_birimde_tahmin_eder_ve_kaydedilir() {
    let k = Klasor::yeni();
    let csv = evler(&k);
    for (tur, uzanti) in [("standart", "json"), ("aralik", "bin")] {
        let model = k.yol(&format!("{tur}.{uzanti}"));
        let (kaydet, yukle) = if uzanti == "json" {
            (
                format!("kaydet(\"{model}\")"),
                format!("yukle(\"{model}\")"),
            )
        } else {
            (
                format!("ikili_kaydet(\"{model}\")"),
                format!("ikili_yukle(\"{model}\")"),
            )
        };
        let c = kos(&format!(
            "tohum(1)\nveri_yukle(\"{csv}\", bolme=0.2, olcekle=\"{tur}\", hedef_olcekle=doğru)\n\
             model_olustur()\nkatman_ekle(yogun(2, 1))\nderle(adam(0.05), mse)\negit(300, 16)\n\
             yazdir(r2_skoru())\nyazdir(mutlak_hata())\nyazdir(degerlendir())\n\
             yazdir(tahmin([[100, 10]])[0][0])\n{kaydet}"
        ));
        assert!(sayi(&c[0]) > 0.999, "{tur}: {c:?}");
        assert!(sayi(&c[1]) < 500.0, "{tur}: {c:?}");
        assert!(sayi(&c[2]) < 500.0 * 500.0, "{tur}: {c:?}");
        assert!((sayi(&c[3]) - 100_000.0).abs() < 1000.0, "{tur}: {c:?}");
        // Ölçek dosyadan gelir; veri ölçeksiz yüklense de ölçütler aynıdır
        let y = kos(&format!(
            "m = {yukle}\nveri = veri_yukle(\"{csv}\", bolme=0.2)\nyazdir(m.r2_skoru(veri))\n\
             yazdir(m.mutlak_hata(veri))\nyazdir(m.degerlendir(veri))\n\
             yazdir(m.tahmin([[100, 10]])[0][0])"
        ));
        assert_eq!(c, y, "{tur}");
    }
}

#[test]
fn devam_eden_egitim_ilk_olcegi_korur() {
    let k = Klasor::yeni();
    let csv = evler(&k);
    // Başka aralıkta ikinci dosya: kendi ölçeği uygulansaydı ağırlıklar anlamını yitirirdi
    let ikinci = k.yaz(
        "iki.csv",
        "m2,yas,fiyat\n400,0,450000\n500,0,550000\n600,1,645000\n",
    );
    let c = kos(&format!(
        "tohum(1)\nv = veri_yukle(\"{csv}\", olcekle=\"standart\", hedef_olcekle=doğru)\n{EV_MODELI}\
         m.egit(v, epoch=300, batch=16)\n\
         w = veri_yukle(\"{ikinci}\", olcekle=\"aralik\", hedef_olcekle=doğru)\n\
         yazdir(m.mutlak_hata(w))\nm.egit(w, epoch=1)\nyazdir(m.tahmin([[100, 10]])[0][0])"
    ));
    assert!(sayi(&c[0]) < 3000.0, "{c:?}");
    assert!((sayi(&c[1]) - 100_000.0).abs() < 20_000.0, "{c:?}");
}

#[test]
fn olceksiz_egitilen_modele_sonradan_olcek_uygulanmaz() {
    let c = kos(
        "tohum(1)\nv = veri_yukle(\"xor\")\nm = Model(Katman.Giris(2), Katman.Yogun(2, \"tanh\"), Katman.Yogun(1, \"sigmoid\"))\n\
         m.derle(Adam(0.1), kayip=\"mse\")\nm.egit(v, epoch=20, batch=4)\na = m.degerlendir(v)\n\
         w = veri_yukle(\"xor\", olcekle=\"standart\")\nyazdir(a == m.degerlendir(w))",
    );
    assert_eq!(c, ["doğru"]);
}

const MEYVE: &str =
    "a,b,tur\n0,0,elma\n0.1,0,elma\n0,0.1,elma\n5,0,\"kara dut\"\n5.1,0,\"kara dut\"\n\
    5,0.1,\"kara dut\"\n0,5,çilek\n0.1,5,çilek\n0,5.1,çilek\n";

fn meyve_modeli(csv: &str, ek: &str) -> String {
    format!(
        "tohum(3)\nv = veri_yukle(\"{csv}\"{ek})\n\
         m = Model(Katman.Giris(2), Katman.Yogun(8, \"relu\"), Katman.Yogun(3, \"softmax\"))\n\
         m.derle(Adam(0.05), kayip=\"capraz_entropi\")\nm.egit(v, epoch=150, batch=9)\n"
    )
}

#[test]
fn yazili_siniflar() {
    let k = Klasor::yeni();
    let csv = k.yaz("m.csv", MEYVE);
    let model = k.yol("m.json");
    let c = kos(&format!(
        "{}yazdir(v.siniflar)\nyazdir(m.tahmin_sinif([[0, 0], [5, 0], [0, 5]]))\n\
         yazdir(m.dogruluk(v.dogrulama), m.f1_skoru(v), m.kesinlik(v), m.duyarlilik(v))\n\
         k = m.karisiklik_matrisi(v)\nyazdir(toplam(k[0]) + toplam(k[1]) + toplam(k[2]))\n\
         yazdir(m.sinif_raporu(v))\nm.kaydet(\"{model}\")",
        meyve_modeli(&csv, ", bolme=0.34")
    ));
    assert_eq!(c[0], "[\"elma\", \"kara dut\", \"çilek\"]");
    assert_eq!(c[1], "[\"elma\", \"kara dut\", \"çilek\"]");
    assert_eq!(c[2], "1 1 1 1");
    assert_eq!(c[3], "3");
    assert!(
        c[4].contains("kara dut") && c[4].contains("duyarlılık"),
        "{}",
        c[4]
    );

    // Sınıfların yalnız bir kısmını içeren dosya modelin kimlikleriyle okunur
    let az = k.yaz(
        "az.csv",
        "a,b,tur\n0,5,çilek\n5,0,kara dut\n0,5,çilek\n5,0,kara dut\n",
    );
    let c = kos(&format!(
        "m = yukle(\"{model}\")\nv = veri_yukle(\"{az}\")\nyazdir(m.dogruluk(v))\n\
         yazdir(m.tahmin_sinif([[0, 5]])[0])"
    ));
    assert_eq!(c, ["1", "çilek"]);

    // Test dosyasında tek sınıf kalsa da ölçülür; eğitimde tek sınıf hatadır
    let tek = k.yaz("tek.csv", "a,b,tur\n0,5,çilek\n0,5,çilek\n");
    let c = kos(&format!(
        "m = yukle(\"{model}\")\nv = veri_yukle(\"{tek}\")\n\
         yazdir(m.dogruluk(v), m.karisiklik_matrisi(v))"
    ));
    assert_eq!(c, ["1 [[0, 0, 0], [0, 0, 0], [0, 0, 2]]"]);
    let ayni_betikte = format!(
        "{}t = veri_yukle(\"{tek}\")\nyazdir(m.dogruluk(t))",
        meyve_modeli(&csv, "")
    );
    assert_eq!(kos(&ayni_betikte), ["1"]);
    dene(&ayni_betikte, true).unwrap();
    let yok = k.yol("henuz_yok.json");
    dene(
        &format!("m = yukle(\"{yok}\")\nv = veri_yukle(\"{tek}\")\nyazdir(m.dogruluk(v))"),
        true,
    )
    .unwrap();
    let h = hata(&meyve_modeli(&tek, ""));
    assert!(h.contains("tek bir sınıf var ('çilek')"), "{h}");

    let yeni = k.yaz(
        "yeni.csv",
        "a,b,tur\n0,5,muz\n5,0,elma\n0,5,muz\n5,0,elma\n",
    );
    let h = hata(&format!(
        "m = yukle(\"{model}\")\nv = veri_yukle(\"{yeni}\", bolme=0.5)\nyazdir(m.dogruluk(v))"
    ));
    assert!(h.contains("'muz' sınıfını model tanımıyor"), "{h}");
}

#[test]
fn sinif_sirasi_secilir_ve_denetlenir() {
    let k = Klasor::yeni();
    let csv = k.yaz(
        "h.csv",
        "x,y\n0,hayır\n1,evet\n0,hayır\n1,evet\n0,hayır\n1,evet\n",
    );
    let c = kos(&format!(
        "tohum(1)\nv = veri_yukle(\"{csv}\", bolme=0.34, siniflar=[\"hayır\", \"evet\"])\n\
         m = Model(Katman.Giris(1), Katman.Yogun(1, \"sigmoid\"))\n\
         m.derle(Adam(0.2), kayip=\"ikili_capraz_entropi\")\nm.egit(v, epoch=200, batch=6)\n\
         yazdir(m.tahmin_sinif([[1], [0]]))\nyazdir(m.tahmin([[1]])[0][0] > 0.5)"
    ));
    assert_eq!(c, ["[\"evet\", \"hayır\"]", "doğru"]);
    for (ek, beklenen) in [
        (
            ", siniflar=[\"hayır\", \"belki\"]",
            "'evet' siniflar listesinde yok",
        ),
        (", siniflar=[\"evet\"]", "en az iki farklı"),
        (", siniflar=3", "siniflar ad listesi"),
        (", hedef_olcekle=doğru", "hedef sütun sınıf adları içeriyor"),
        (", olcekle=\"log\"", "olcekle \"standart\""),
        (", bos=\"sil\"", "bos \"ortalama\""),
    ] {
        let h = hata(&format!("veri_yukle(\"{csv}\"{ek})"));
        assert!(h.contains(beklenen), "{ek}: {h}");
    }
    let karisik = k.yaz("k.csv", "x,y\n0,hayır\n1,7\n");
    let h = hata(&format!("veri_yukle(\"{karisik}\")"));
    assert!(
        h.contains("2. veri satırı") && h.contains("hem yazı"),
        "{h}"
    );
}

#[test]
fn sinif_sayisi_modele_uymazsa_soylenir() {
    let k = Klasor::yeni();
    let csv = k.yaz("m.csv", MEYVE);
    let h = hata(&format!(
        "v = veri_yukle(\"{csv}\")\nm = Model(Katman.Giris(2), Katman.Yogun(2, \"softmax\"))\n\
         m.derle(Adam(0.1), kayip=\"capraz_entropi\")\nm.egit(v, epoch=1)"
    ));
    assert!(h.contains("3 sınıf var (elma, kara dut, çilek)"), "{h}");
}

#[test]
fn bos_hucre_kurallari() {
    let k = Klasor::yeni();
    let csv = k.yaz("b.csv", "a,b,y\n1,10,1\n,20,2\n3,NA,3\n8,60,4\n");
    let h = dene(&format!("veri_yukle(\"{csv}\")"), true).unwrap_err();
    assert!(
        h.contains("2. veri satırı, 1. sütun: boş hücre") && h.contains("bos=\"ortalama\""),
        "{h}"
    );

    let oku = |kural: turk::veri::BosKurali| {
        let ayar = turk::veri::CsvAyarlari {
            bos: kural,
            ..Default::default()
        };
        let v = turk::veri::CsvVeriAkisi::ayarlarla(&csv, None, None, &ayar, None::<fn(usize)>)
            .unwrap();
        let mut satirlar: Vec<Vec<f64>> = v
            .epoch_batchleri(10)
            .unwrap()
            .flat_map(|b| {
                let (x, y) = b.unwrap();
                x.rows()
                    .into_iter()
                    .zip(y.iter())
                    .map(|(s, y)| {
                        s.iter()
                            .chain([y])
                            .map(|&v| turk::dtype::to_f64(v))
                            .collect()
                    })
                    .collect::<Vec<Vec<f64>>>()
            })
            .collect();
        satirlar.sort_by(|a, b| a[2].total_cmp(&b[2]));
        satirlar
    };
    use turk::veri::BosKurali::*;
    assert_eq!(
        oku(Ortalama)[1..3],
        [vec![4.0, 20.0, 2.0], vec![3.0, 30.0, 3.0]]
    );
    assert_eq!(
        oku(Ortanca)[1..3],
        [vec![3.0, 20.0, 2.0], vec![3.0, 20.0, 3.0]]
    );
    assert_eq!(
        oku(Sabit(0.0))[1..3],
        [vec![0.0, 20.0, 2.0], vec![3.0, 0.0, 3.0]]
    );
    assert_eq!(oku(Atla), [vec![1.0, 10.0, 1.0], vec![8.0, 60.0, 4.0]]);

    // Hedef doldurulmaz; atlanan satırlar hata mesajındaki numarayı kaydırmaz
    let hedefsiz = k.yaz("h.csv", "a,y\n1,1\n2,\n3,3\n");
    let h = hata(&format!("veri_yukle(\"{hedefsiz}\", bos=\"ortalama\")"));
    assert!(h.contains("hedef değeri boş"), "{h}");
    let bozuk = k.yaz("z.csv", "a,y\n,1\n2,2\nx,3\n");
    let h = hata(&format!(
        "veri_yukle(\"{bozuk}\", bos=\"atla\", olcekle=\"aralik\")"
    ));
    assert!(h.contains("3. veri satırı"), "{h}");
    // İlk hücresi boş, başlıksız dosyanın ilk satırı başlık sanılmaz
    let basliksiz = k.yaz("n.csv", ",2,0\n1,2,1\n");
    assert_eq!(
        turk::veri::csv_semasi_oku(&basliksiz, None)
            .unwrap()
            .indeks
            .toplam_satir,
        2
    );
}

#[test]
fn olcek_dogrulama_satirlarini_gormez() {
    let k = Klasor::yeni();
    let csv = evler(&k);
    let ayar = turk::veri::CsvAyarlari {
        olcekle: Some(turk::veri::OlcekTuru::Standart),
        ..Default::default()
    };
    let v = turk::veri::CsvVeriAkisi::ayarlarla(&csv, None, Some(0.3), &ayar, None::<fn(usize)>)
        .unwrap();
    let (x, _) = v.epoch_batchleri(1000).unwrap().next().unwrap().unwrap();
    let ort = x.column(0).mean().unwrap();
    let olcek = v.hazirlik().ozellik.as_ref().unwrap();
    assert!((olcek.kaydirma[0] - ort).abs() < 1e-3);
    let z = olcek.uygula(&x.view()).unwrap();
    assert!(z.column(1).mean().unwrap().abs() < 1e-4);
    assert!((z.column(1).std(0.0) - 1.0).abs() < 1e-4);
}

#[test]
fn sabit_sutun_sonsuz_uretmez() {
    let k = Klasor::yeni();
    let csv = k.yaz("s.csv", "a,b,y\n0.1,1,1\n0.1,2,2\n0.1,3,3\n");
    for tur in ["standart", "aralik"] {
        let c = kos(&format!(
            "v = veri_yukle(\"{csv}\", olcekle=\"{tur}\")\n{EV_MODELI}\
             g = m.egit(v, epoch=3)\nyazdir(m.tahmin([[0.1, 2]])[0][0] < 1000)"
        ));
        assert_eq!(c, ["doğru"]);
    }
}

#[test]
fn olcutler_yanlis_modelde_yaniltmaz() {
    let k = Klasor::yeni();
    let csv = evler(&k);
    let ev = format!("v = veri_yukle(\"{csv}\", bolme=0.2)\n{EV_MODELI}");
    for o in [
        "f1_skoru",
        "kesinlik",
        "duyarlilik",
        "karisiklik_matrisi",
        "sinif_raporu",
    ] {
        let h = hata(&format!("{ev}yazdir(m.{o}(v))"));
        assert!(h.contains("yalnız sınıflandırmada"), "{o}: {h}");
    }
    let h = hata(&format!("{ev}m.tahmin_sinif([[1, 2]])"));
    assert!(h.contains("sayı tahmin ediyor"), "{h}");
    let meyve = k.yaz("m.csv", MEYVE);
    for o in ["r2_skoru", "mutlak_hata"] {
        let h = hata(&format!(
            "{}yazdir(m.{o}(v))",
            meyve_modeli(&meyve, ", bolme=0.34")
        ));
        assert!(h.contains("sayı tahmininde kullanılır"), "{o}: {h}");
    }
    let h = hata(
        "v = veri_yukle(\"kume\", hedef_olcekle=doğru)\nm = Model(Katman.Giris(2), Katman.Yogun(1, \"sigmoid\"))\n\
         m.derle(Adam(0.1), kayip=\"ikili_capraz_entropi\")\nm.egit(v, epoch=1)"
    );
    assert!(h.contains("hedef_olcekle sayı tahmini içindir"), "{h}");
}

#[test]
fn model_dosyasi_yokken_denetim_surer() {
    let k = Klasor::yeni();
    let yok = k.yol("yok.json");
    dene(
        &format!(
            "m = yukle(\"{yok}\")\nv = veri_yukle(\"kume\", bolme=0.2)\n\
             yazdir(yuvarla(m.dogruluk(v), 2), m.katman_sayisi, m.tahmin([[1, 2]])[0][0] * 2)\n\
             m.egit(v, epoch=2)\nyazdir(m.tahmin_sinif([[1, 2]])[0])\nm.kaydet(\"{yok}\")\n\
             yazdir(m.karisiklik_matrisi(v)[0][1])"
        ),
        true,
    )
    .unwrap();
    assert!(!std::path::Path::new(&yok).exists());
    // `yukle` edilen kopya ile etkin model ayrıdır
    let model = k.yol("m.json");
    let c = kos(&format!(
        "tohum(1)\nmodel_olustur()\nkatman_ekle(yogun(2, 1, \"sigmoid\"))\nderle(adam(0.1), mse)\n\
         kaydet(\"{model}\")\nm = yukle(\"{model}\")\na = tahmin([[1, 2]])[0][0]\n\
         v = veri_yukle(\"kume\")\nm.egit(v, epoch=5)\n\
         yazdir(a == tahmin([[1, 2]])[0][0], a == m.tahmin([[1, 2]])[0][0])"
    ));
    assert_eq!(c, ["doğru yanlış"]);
}

#[test]
fn onnx_ham_birimle_calisir() {
    let k = Klasor::yeni();
    let csv = evler(&k);
    for ad in ["m.onnx", "m.onnx.json"] {
        let yol = k.yol(ad);
        let c = dene(
            &format!(
                "tohum(1)\nveri_yukle(\"{csv}\", olcekle=\"standart\", hedef_olcekle=doğru)\n\
                 model_olustur()\nkatman_ekle(yogun(2, 4, \"relu\"))\nkatman_ekle(yogun(4, 1))\n\
                 derle(adam(0.05), mse)\negit(100, 16)\na = tahmin([[100, 10]])[0][0]\n\
                 onnx_disa_aktar(\"{yol}\")\nonnx_ice_aktar(\"{yol}\")\n\
                 b = tahmin([[100, 10]])[0][0]\nyazdir(mutlak(a - b) / a < 0.00001, a > 50000)"
            ),
            false,
        )
        .unwrap();
        assert_eq!(c, ["doğru doğru"], "{ad}");
    }
}

#[test]
fn bozuk_olcekli_model_dosyasi_reddedilir() {
    let k = Klasor::yeni();
    let csv = evler(&k);
    let model = k.yol("m.json");
    kos(&format!(
        "v = veri_yukle(\"{csv}\", olcekle=\"standart\")\n{EV_MODELI}m.egit(v, epoch=1)\nm.kaydet(\"{model}\")"
    ));
    let mut j: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&model).unwrap()).unwrap();
    j["hazirlik"]["ozellik"]["bolen"][0] = 0.0.into();
    std::fs::write(&model, j.to_string()).unwrap();
    assert!(hata(&format!("yukle(\"{model}\")")).contains("ölçek bilgisi bozuk"));
}

#[test]
fn ornek_betikler() {
    let c = kos(include_str!("../examples/meyve_siniflari.turk"));
    assert!(sayi(c[1].trim_start_matches("Doğruluk:")) > 0.8, "{c:?}");
    let k = Klasor::yeni();
    let c = kos(&include_str!("../examples/ev_fiyati.turk")
        .replace("egitim_ev_model.json", &k.yol("e.json")));
    assert!(sayi(c[0].trim_start_matches("R²:")) > 0.9, "{c:?}");
}
