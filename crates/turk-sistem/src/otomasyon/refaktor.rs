//! TÜRK otonom proje refaktörü — dosya analizi ve değişiklik planı.
//!
//! Bu modül dosya yazmaz: [`refaktor_planla`] farkı onaya sunulacak planı kurar; yazma,
//! derleme ve geri alma `derleyici::degisikligi_uygula` işidir.

use super::degisiklik::{DegisiklikPlani, DosyaDegisikligi, PlanTuru};
use super::guvenlik;
use super::kod_ustasi::{cozumle_yol, dosya_oku, kod_ekle, SatirliMetin};
use super::sistem::proje_kok_dizini;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

pub const REFAKTOR_BASARI: &str =
    "✓ [REFAKTÖR] Geliştirme tamamlandı ve kararlı şekilde derlendi, hazır!";

/// Yerel akıl süzgeci çıktısı
#[derive(Debug, Clone)]
struct RefaktorPlani {
    hedef_satir: String,
    enjekte_kod: String,
    aciklama: String,
    yorum_temizligi: bool,
}

/// Özette adı yazılan olası bağımlı dosya sayısı.
const GOSTERILEN_BAGIMLI: usize = 5;

/// Refaktörün tam değişiklik planı: oku → planla → bellekte düzenle → bağımlıları tara.
/// Hiçbir dosyaya yazmaz.
pub(crate) fn refaktor_planla(yol: &str, istek: &str) -> Result<DegisiklikPlani, String> {
    let tam = guvenlik::yazma_yolu_dogrula(&cozumle_yol(yol)?)?;
    let eski = dosya_oku(yol)?;
    let plan = akil_suzgeci(&eski, yol, istek);
    let taban = if plan.yorum_temizligi {
        yorum_satirlari_temizle(&eski)
    } else {
        eski.clone()
    };
    let (yeni, _) = kod_ekle(&taban, &plan.hedef_satir, &plan.enjekte_kod)?;

    let bagimlilar = proje_geneli_tara(yol, &plan.enjekte_kod)?;
    let bagimli_notu = if bagimlilar.is_empty() {
        String::new()
    } else {
        format!(
            "; olası bağımlı {} dosya (metin taraması): {}{}",
            bagimlilar.len(),
            bagimlilar
                .iter()
                .take(GOSTERILEN_BAGIMLI)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
            if bagimlilar.len() > GOSTERILEN_BAGIMLI {
                "…"
            } else {
                ""
            }
        )
    };
    DegisiklikPlani::yeni(
        PlanTuru::Refaktor,
        format!("Refaktör: {yol}"),
        &format!(
            "{}; yazılır ve proje derlenir, derlenmezse geri alınır{bagimli_notu}",
            plan.aciklama
        ),
        vec![DosyaDegisikligi {
            yol: tam,
            eski,
            yeni,
        }],
        Some(".".into()),
    )
    .ok_or_else(|| "Refaktör bu dosyada bir değişiklik üretmedi.".into())
}

/// `src/` altındaki dosyaları ayrı bir thread'de tarar; hedef dosyaya referans veriyor
/// *olabilecek* dosyaları döndürür.
///
/// Sınırlama: bu bir Rust sözdizimi (AST) analizi değil, metin aramasıdır. Hedefin modül
/// yolu ya da tanımladığı simge adları dosya metninde geçiyorsa dosya bağımlı sayılır.
/// Yeniden adlandırılmış içe aktarmaları, makrolarla üretilen adları, glob içe aktarmaları
/// ve `src/` dışındaki dosyaları kaçırabilir; yorum ya da dize içindeki eşleşmeleri de
/// bağımlılık sayar. Sonuç yalnızca onay penceresinde bilgi olarak
/// gösterilir; doğruluk güvencesi bütün projeyi derleyen `cargo check` ve başarısızlıkta
/// geri almadır.
pub fn proje_geneli_tara(hedef_yol: &str, eklenen_kod: &str) -> Result<Vec<String>, String> {
    let hedef = hedef_yol.to_string();
    let kod = eklenen_kod.to_string();
    std::thread::Builder::new()
        .name("turk-refaktor-tara".into())
        .spawn(move || proje_geneli_tara_sync(&hedef, &kod))
        .map_err(|e| format!("refaktör tarama thread'i başlatılamadı: {e}"))?
        .join()
        .map_err(|_| "refaktör tarama thread'i panikledi.".to_string())?
}

fn proje_geneli_tara_sync(hedef_yol: &str, eklenen_kod: &str) -> Result<Vec<String>, String> {
    let hedef_tam = cozumle_yol(hedef_yol)?;
    let hedef_icerik = dosya_oku(hedef_yol)?;
    let simgeler = dosyadan_simgeleri_cikar(&hedef_icerik);
    let simgeler = simgeler
        .union(&dosyadan_simgeleri_cikar(eklenen_kod))
        .cloned()
        .collect::<HashSet<_>>();
    let mod_yollari = modul_yollarini_cikar(&hedef_tam);

    let mut bagimlilar = Vec::new();
    for dosya in src_rs_dosyalarini_topla()? {
        if dosya == hedef_tam {
            continue;
        }
        let yol_str = dosya
            .strip_prefix(proje_kok_dizini())
            .unwrap_or(&dosya)
            .to_string_lossy()
            .replace('\\', "/");
        let icerik = fs::read_to_string(&dosya).map_err(|e| {
            format!(
                "Bağımlılık taraması okuma hatası ({}): {e}",
                dosya.display()
            )
        })?;
        if dosya_bagimli_mi(&icerik, &mod_yollari, &simgeler) {
            bagimlilar.push(yol_str);
        }
    }
    bagimlilar.sort();
    Ok(bagimlilar)
}

fn src_rs_dosyalarini_topla() -> Result<Vec<PathBuf>, String> {
    let src = proje_kok_dizini().join("src");
    if !src.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    src_dizin_gez(&src, &mut out)?;
    Ok(out)
}

fn src_dizin_gez(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for girdi in
        fs::read_dir(dir).map_err(|e| format!("Dizin okunamadı ({}): {e}", dir.display()))?
    {
        let girdi = girdi.map_err(|e| format!("Dizin girdisi hatası: {e}"))?;
        let yol = girdi.path();
        if yol.is_dir() {
            src_dizin_gez(&yol, out)?;
        } else if yol.extension().is_some_and(|e| e == "rs") {
            out.push(yol);
        }
    }
    Ok(())
}

fn modul_yollarini_cikar(dosya: &Path) -> Vec<String> {
    let src = proje_kok_dizini().join("src");
    let rel = dosya.strip_prefix(&src).unwrap_or(dosya).with_extension("");
    let parcalar: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if parcalar.is_empty() {
        return Vec::new();
    }
    let mut yollar = vec![parcalar.join("::")];
    if let Some(son) = parcalar.last() {
        yollar.push(son.clone());
    }
    if parcalar.len() >= 2 {
        yollar.push(format!("{}::{}", parcalar[0], parcalar[1]));
    }
    yollar
}

fn dosyadan_simgeleri_cikar(icerik: &str) -> HashSet<String> {
    let mut simgeler = HashSet::new();
    for satir in icerik.lines() {
        let t = satir.trim();
        for on_ek in [
            "pub fn ",
            "fn ",
            "pub struct ",
            "struct ",
            "pub enum ",
            "enum ",
            "pub trait ",
            "trait ",
            "impl ",
            "type ",
            "pub type ",
        ] {
            if let Some(rest) = t.strip_prefix(on_ek) {
                let ad = rest
                    .split(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if !ad.is_empty() && ad != "main" {
                    simgeler.insert(ad.to_string());
                }
            }
        }
    }
    simgeler
}

fn dosya_bagimli_mi(icerik: &str, mod_yollari: &[String], simgeler: &HashSet<String>) -> bool {
    for yol in mod_yollari {
        if icerik.contains(yol) {
            return true;
        }
        let alt = yol.replace("::", "/");
        if icerik.contains(&alt) {
            return true;
        }
    }
    for simge in simgeler {
        if icerik.contains(simge) {
            return true;
        }
    }
    false
}

/// Dosya içeriği + istek → enjeksiyon planı (yerel kural matrisi).
fn akil_suzgeci(icerik: &str, yol: &str, istek: &str) -> RefaktorPlani {
    let k = crate::otomasyon::guvenlik::kucuk_harf(istek);
    let hedef = enjeksiyon_hedefi_bul(icerik);
    let rust = yol.ends_with(".rs");

    let yorum_temizligi =
        k.contains("yorum") && (k.contains("temiz") || k.contains("sil") || k.contains("optimize"));

    if k.contains("siber") || k.contains("cyber") || k.contains("neon") {
        return RefaktorPlani {
            hedef_satir: hedef,
            enjekte_kod: if rust {
                siber_yardimci_fonksiyon()
            } else {
                "// TÜRK siber refaktör — telemetri etiketi aktif".into()
            },
            aciklama: "Siber telemetri yardımcısı eklenecek".into(),
            yorum_temizligi,
        };
    }

    if k.contains("optimize")
        || k.contains("optimiz")
        || k.contains("iyileştir")
        || k.contains("iyilestir")
    {
        return RefaktorPlani {
            hedef_satir: hedef,
            enjekte_kod: if rust {
                performans_yardimci_fonksiyon()
            } else {
                "// TÜRK refaktör — performans notu".into()
            },
            aciklama: "Performans izleme yardımcısı eklenecek".into(),
            yorum_temizligi,
        };
    }

    if k.contains("helper")
        || k.contains("yardımcı")
        || k.contains("yardimci")
        || k.contains("fonksiyon")
    {
        return RefaktorPlani {
            hedef_satir: hedef,
            enjekte_kod: if rust {
                genel_yardimci_fonksiyon()
            } else {
                "// TÜRK refaktör — genel yardımcı blok".into()
            },
            aciklama: "Genel yardımcı fonksiyon eklenecek".into(),
            yorum_temizligi,
        };
    }

    RefaktorPlani {
        hedef_satir: hedef,
        enjekte_kod: if rust {
            genel_yardimci_fonksiyon()
        } else {
            format!(
                "// TÜRK refaktör — otomatik geliştirme: {}",
                istek.chars().take(60).collect::<String>()
            )
        },
        aciklama: "Genel otonom geliştirme uygulanacak".into(),
        yorum_temizligi,
    }
}

fn enjeksiyon_hedefi_bul(icerik: &str) -> String {
    let mut son_fn: Option<String> = None;
    for satir in icerik.lines() {
        let t = satir.trim();
        if t.starts_with("pub fn ") || t.starts_with("fn ") {
            son_fn = Some(satir.to_string());
        }
    }
    if let Some(f) = son_fn {
        return f;
    }
    for satir in icerik.lines() {
        let t = satir.trim();
        if t.starts_with("impl ") {
            return satir.to_string();
        }
    }
    icerik.lines().next().unwrap_or("fn main").to_string()
}

fn yorum_satirlari_temizle(icerik: &str) -> String {
    let mut metin = SatirliMetin::yeni(icerik);
    metin.sakla(|satir| {
        let t = satir.trim();
        let bos_yorum = t.starts_with("//") && t.len() <= 3;
        let bos_todo = t.starts_with("// TODO") && t.len() < 8;
        !(t.is_empty() || bos_yorum || bos_todo)
    });
    metin.metin()
}

fn siber_yardimci_fonksiyon() -> String {
    r#"
/// TÜRK siber telemetri etiketi — otonom refaktör.
#[allow(dead_code)]
fn turk_siber_etiket() -> &'static str {
    "◈ SİBER DALGA — TÜRK refaktör aktif"
}
"#
    .trim()
    .to_string()
}

fn performans_yardimci_fonksiyon() -> String {
    r#"
/// TÜRK performans izleme notu — refaktör yardımcısı.
#[inline]
#[allow(dead_code)]
fn turk_perf_notu(ham: &str) -> String {
    format!("[TÜRK-PERF] {ham}")
}
"#
    .trim()
    .to_string()
}

fn genel_yardimci_fonksiyon() -> String {
    r#"
/// TÜRK otonom refaktör yardımcısı.
#[allow(dead_code)]
fn turk_refaktor_yardimci() -> bool {
    true
}
"#
    .trim()
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_akil_suzgeci_siber() {
        let plan = akil_suzgeci("fn main() {}", "test.rs", "siber özellik ekle");
        assert!(plan.enjekte_kod.contains("turk_siber_etiket"));
    }

    /// Planlama diske yazmaz; fark bütün değişikliği gösterir.
    #[test]
    fn plan_dosyaya_dokunmaz_ve_farki_gosterir() {
        let hedef = guvenlik::test_ortami().join("refaktor_plan.rs");
        let ozgun = "fn a() {}\n//\n\nfn b() {\n    let x = 1;\n}\n";
        fs::write(&hedef, ozgun).unwrap();
        let plan = refaktor_planla(&hedef.to_string_lossy(), "yorumları temizle, siber").unwrap();
        assert_eq!(fs::read_to_string(&hedef).unwrap(), ozgun);
        assert!(plan.ozet().starts_with("Refaktör: "), "{}", plan.ozet());
        assert!(
            plan.fark().contains("\n-//\n") && plan.fark().contains("\n+fn turk_siber_etiket()"),
            "{}",
            plan.fark()
        );
        assert!(plan.dosyalar()[0].yeni.contains("turk_siber_etiket"));
    }

    #[test]
    fn hedefsiz_ya_da_kok_disi_dosya_planlanmaz() {
        let hedef = guvenlik::test_ortami().join("refaktor_bos.rs");
        fs::write(&hedef, "").unwrap();
        assert!(refaktor_planla(&hedef.to_string_lossy(), "siber").is_err());
        let disari = guvenlik::test_ortami().join("../turk_refaktor_kok_disi.rs");
        let e = refaktor_planla(&disari.to_string_lossy(), "siber").unwrap_err();
        assert!(e.contains("çalışma kökü dışında"), "{e}");
    }

    #[test]
    fn test_yorum_temizligi() {
        let girdi = "fn a() {}\n//\n\nfn b() {}\n";
        let cikti = yorum_satirlari_temizle(girdi);
        assert!(!cikti.contains("\n//\n"));
        assert_eq!(
            yorum_satirlari_temizle("fn a() {}\r\n//\r\nfn b() {}\r\n"),
            "fn a() {}\r\nfn b() {}\r\n"
        );
    }

    #[test]
    fn test_simgeleri_cikar() {
        /// TÜRK performans izleme notu — refaktör yardımcısı.
        #[inline]
        #[allow(dead_code)]
        fn turk_perf_notu(ham: &str) -> String {
            format!("[TÜRK-PERF] {ham}")
        }
        let simgeler = dosyadan_simgeleri_cikar("pub fn foo() {}\nstruct Bar {}");
        assert!(simgeler.contains("foo"));
        assert!(simgeler.contains("Bar"));
    }
}
