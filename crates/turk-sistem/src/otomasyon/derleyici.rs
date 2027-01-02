//! TÜRK terminal derleyici otomasyonu — cargo check ve onarım önerisi.
//!
//! Onarım dosyaya doğrudan yazılmaz: [`onarim_oner`] projeyi denetler ve düzeltmeleri bir
//! [`DegisiklikPlani`] olarak döndürür; kullanıcı farkı onaylayınca [`degisikligi_uygula`]
//! yazar ve yeniden derler. Derleme yeni hatalar gösterirse yazılanlar geri alınır ve bütün
//! düzeltmeleri içeren yeni bir plan önerilir.

use super::degisiklik::{self, DegisiklikPlani, DosyaDegisikligi, PlanTuru};
use super::guvenlik;
use super::kod_ustasi::SatirliMetin;
use super::refaktor::REFAKTOR_BASARI;
use super::sistem::proje_kok_dizini;
use serde_json::Value;
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;

const MAX_ONARIM_DENEMESI: usize = 4;

/// Derleyici mesajı
#[derive(Debug, Clone)]
pub struct DerlemeHatasi {
    pub dosya: String,
    pub satir: u32,
    pub mesaj: String,
    pub seviye: String,
}

/// `cargo check --message-format=json` çıktısı
#[derive(Debug)]
pub struct CargoCheckSonuc {
    pub basarili: bool,
    pub ham_cikti: String,
    pub hatalar: Vec<DerlemeHatasi>,
    pub uyarilar: Vec<DerlemeHatasi>,
}

fn cargo_komutu() -> Command {
    #[cfg(windows)]
    if let Ok(home) = std::env::var("USERPROFILE") {
        let cargo = PathBuf::from(home)
            .join(".cargo")
            .join("bin")
            .join("cargo.exe");
        if cargo.is_file() {
            return Command::new(cargo);
        }
    }
    Command::new("cargo")
}

fn proje_dizini(yol: &str) -> PathBuf {
    if yol.trim().is_empty() || yol == "." {
        proje_kok_dizini()
    } else {
        PathBuf::from(yol)
    }
}

/// Proje kökünde cargo check çalıştırır (senkron — arka plan thread'inde çağrılır).
pub(crate) fn cargo_check_json(proje_yolu: &str) -> Result<CargoCheckSonuc, String> {
    let dir = proje_dizini(proje_yolu);
    if !dir.join("Cargo.toml").is_file() {
        return Err(format!("Cargo.toml bulunamadı: {}", dir.display()));
    }
    super::guvenlik::yazma_yolu_dogrula(&dir)?;

    let out = super::guvenlik::zaman_asimli_calistir(
        cargo_komutu()
            .args(["check", "--message-format=json"])
            .current_dir(&dir),
        super::guvenlik::CARGO_ZAMAN_ASIMI,
    )
    .map_err(|e| format!("cargo çalıştırılamadı: {e}"))?;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let birlesik = format!("{stdout}{stderr}");
    let (hatalar, uyarilar) = json_mesajlari_ayikla(&birlesik);

    Ok(CargoCheckSonuc {
        basarili: out.status.success() && hatalar.is_empty(),
        ham_cikti: birlesik,
        hatalar,
        uyarilar,
    })
}

/// Hatanın yeri birincil aralıktır. İlk sıradaki çoğu kez yalnız ilgili yerdir (ör.
/// «expected `;`» için sonraki satır); birincil yoksa o kullanılır.
pub(crate) fn hata_araligi(mesaj: &Value) -> Option<&Value> {
    let araliklar = mesaj.get("spans")?.as_array()?;
    araliklar
        .iter()
        .find(|s| s["is_primary"] == true)
        .or_else(|| araliklar.first())
}

fn json_mesajlari_ayikla(cikti: &str) -> (Vec<DerlemeHatasi>, Vec<DerlemeHatasi>) {
    let mut hatalar = Vec::new();
    let mut uyarilar = Vec::new();
    let mut gorulen = HashSet::new();

    for satir in cikti.lines() {
        let satir = satir.trim();
        if satir.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(satir) else {
            continue;
        };
        if v.get("reason").and_then(|r| r.as_str()) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = v.get("message") else {
            continue;
        };
        let seviye = msg
            .get("level")
            .and_then(|l| l.as_str())
            .unwrap_or("unknown")
            .to_string();

        if seviye != "error" && seviye != "warning" {
            continue;
        }

        let aciklama = msg
            .get("message")
            .and_then(|m| m.as_str())
            .or_else(|| msg.get("rendered").and_then(|m| m.as_str()))
            .unwrap_or("bilinmeyen mesaj")
            .lines()
            .next()
            .unwrap_or("bilinmeyen mesaj")
            .to_string();

        let (dosya, satir_no) = hata_araligi(msg)
            .map(|span| {
                (
                    span.get("file_name")
                        .and_then(|f| f.as_str())
                        .unwrap_or("?")
                        .to_string(),
                    span.get("line_start").and_then(|l| l.as_u64()).unwrap_or(0) as u32,
                )
            })
            .unwrap_or_else(|| ("?".into(), 0));

        let kayit = DerlemeHatasi {
            dosya,
            satir: satir_no,
            mesaj: aciklama,
            seviye: seviye.clone(),
        };

        let anahtar = (
            kayit.dosya.clone(),
            kayit.satir,
            kayit.mesaj.clone(),
            seviye.clone(),
        );
        if !gorulen.insert(anahtar) {
            continue;
        }

        if seviye == "error" {
            hatalar.push(kayit);
        } else {
            uyarilar.push(kayit);
        }
    }

    (hatalar, uyarilar)
}

/// Derleyici mesajının gösterdiği satırı sezgisel olarak düzeltir: (yeni içerik, yapılan iş).
/// Diske dokunmaz.
fn hata_duzelt(icerik: &str, hata: &DerlemeHatasi) -> Result<(String, &'static str), String> {
    let mut metin = SatirliMetin::yeni(icerik);
    let satir_sayisi = metin.sayi();
    let mesaj_k = hata.mesaj.to_lowercase();
    let satir = (hata.satir as usize)
        .checked_sub(1)
        .and_then(|i| metin.satir_mut(i))
        .ok_or("Satır aralık dışı.")?;

    let is = if (mesaj_k.contains("expected `;`") || mesaj_k.contains("expected semicolon"))
        && !satir.trim_end().ends_with(';')
        && !satir.trim().is_empty()
    {
        satir.push(';');
        "noktalı virgül eklenir"
    } else if mesaj_k.contains("expected `}`") || mesaj_k.contains("unclosed delimiter") {
        metin.ekle(satir_sayisi, "}");
        "kapanış süslü parantez eklenir"
    } else if (mesaj_k.contains("unused import") || mesaj_k.contains("is never used"))
        && satir.trim_start().starts_with("use ")
    {
        *satir = format!("// TÜRK otomatik: {satir}");
        "kullanılmayan import yorumlanır"
    } else if mesaj_k.contains("cannot find") && mesaj_k.contains("main") {
        metin.ekle(satir_sayisi, "fn main() {}");
        "fn main iskeleti eklenir"
    } else {
        return Err("otomatik düzeltme yok".into());
    };
    Ok((metin.metin(), is))
}

/// Derleyici mesajlarından onarım planı kurar; diske yazmaz.
///
/// `taban` şu an diskte uygulanmış ama geri alınacak değişikliklerdir: yeni plan onların
/// üstüne kurulur ve özgün dosyadan başlar. Yeni bir düzeltme bulunamazsa `None`.
fn onarim_plani(
    mesajlar: &[DerlemeHatasi],
    proje: &str,
    taban: &[DosyaDegisikligi],
    tur: PlanTuru,
    log: &mut Vec<String>,
) -> Option<DegisiklikPlani> {
    let mut dosyalar = taban.to_vec();
    let mut bulundu = false;
    for h in mesajlar {
        let sonuc = (|| {
            if h.dosya == "?" {
                return Err("dosya konumu yok".to_string());
            }
            let yol = guvenlik::yazma_yolu_dogrula(&proje_dizini(proje).join(&h.dosya))?;
            let i = match dosyalar.iter().position(|d| d.yol == yol) {
                Some(i) => i,
                None => {
                    let icerik = std::fs::read_to_string(&yol)
                        .map_err(|e| format!("okunamadı ({}): {e}", yol.display()))?;
                    dosyalar.push(DosyaDegisikligi {
                        yol,
                        eski: icerik.clone(),
                        yeni: icerik,
                    });
                    dosyalar.len() - 1
                }
            };
            let (yeni, is) = hata_duzelt(&dosyalar[i].yeni, h)?;
            dosyalar[i].yeni = yeni;
            Ok(is)
        })();
        log.push(format!(
            "▸ [DERLE] {}:{} → {} ({})",
            h.dosya,
            h.satir,
            h.mesaj,
            match sonuc {
                Ok(is) => {
                    bulundu = true;
                    format!("öneri: {is}")
                }
                Err(e) => e,
            }
        ));
    }
    if !bulundu {
        return None;
    }
    let ad = match tur {
        PlanTuru::Refaktor => "Refaktör ve otomatik onarım",
        _ => "Otomatik onarım",
    };
    DegisiklikPlani::yeni(
        tur,
        format!("{ad}: {proje}"),
        "yazılır ve derlenir, derlenmezse geri alınır",
        dosyalar,
        Some(proje.to_string()),
    )
}

/// Projeyi denetler ve onarım önerir; hiçbir dosyayı değiştirmez.
pub(crate) fn onarim_oner(
    proje: &str,
    uyarilari_temizle: bool,
) -> (String, Option<DegisiklikPlani>) {
    onarim_oner_ic(proje, uyarilari_temizle, cargo_check_json)
}

fn onarim_oner_ic(
    proje: &str,
    uyarilari_temizle: bool,
    denetle: impl Fn(&str) -> Result<CargoCheckSonuc, String>,
) -> (String, Option<DegisiklikPlani>) {
    let mut log = vec![format!(
        "▸ [DERLE] cargo check ({})",
        proje_dizini(proje).display()
    )];
    let sonuc = match denetle(proje) {
        Ok(s) => s,
        Err(e) => return (format!("✗ [DERLE] otonom derleme başarısız: {e}"), None),
    };
    let plan = if sonuc.basarili {
        log.push(format!(
            "✓ [DERLE] proje derleniyor ({} uyarı)",
            sonuc.uyarilar.len()
        ));
        uyarilari_temizle
            .then(|| onarim_plani(&sonuc.uyarilar, proje, &[], PlanTuru::Onarim, &mut log))
            .flatten()
    } else {
        log.push(derlenmedi_satiri(&sonuc));
        onarim_plani(&sonuc.hatalar, proje, &[], PlanTuru::Onarim, &mut log)
    }
    .map(|p| p.onarim_ayari(uyarilari_temizle, 1));
    if plan.is_some() {
        log.push("▸ [DERLE] hiçbir dosya değiştirilmedi; önerilen fark onayını bekliyor.".into());
    } else if !sonuc.basarili {
        log.push("✗ [DERLE] otomatik onarım mümkün değil — manuel müdahale gerekli.".into());
    }
    (log.join("\n"), plan)
}

fn derlenmedi_satiri(sonuc: &CargoCheckSonuc) -> String {
    if sonuc.hatalar.is_empty() {
        // Ör. derleme betiği ya da bağımlılık çözümü hatası: bunu temiz diye raporlama.
        "✗ [DERLE] cargo check başarısız bitti; derleyici hatası ayrıştırılamadı — çıktıyı elle \
         incele."
            .into()
    } else {
        format!("✗ [DERLE] proje derlenmiyor: {} mesaj", sonuc.hatalar.len())
    }
}

/// Onaylanan planı yazar ve projeyi derler. Derlenmezse yazılanları geri alır ve, yeni
/// düzeltme bulunduysa, hepsini içeren bir sonraki planı döndürür (ayrıca onaylanır).
pub(crate) fn degisikligi_uygula(plan: &DegisiklikPlani) -> (String, Option<DegisiklikPlani>) {
    degisikligi_uygula_ic(plan, cargo_check_json)
}

fn degisikligi_uygula_ic(
    plan: &DegisiklikPlani,
    denetle: impl Fn(&str) -> Result<CargoCheckSonuc, String>,
) -> (String, Option<DegisiklikPlani>) {
    let etiket = match plan.tur() {
        PlanTuru::Refaktor => "[REFAKTÖR]",
        PlanTuru::Onarim => "[DERLE]",
        PlanTuru::Kurtarma => "[KURTARMA]",
    };
    let uygulanan = match degisiklik::uygula(plan) {
        Ok(u) => u,
        Err(e) => return (format!("✗ {etiket} {e}"), None),
    };
    let mut log: Vec<String> = plan
        .dosyalar()
        .iter()
        .map(|d| format!("▸ {etiket} yazıldı: {}", d.yol.display()))
        .collect();
    let Some(proje) = plan.proje() else {
        uygulanan.kesinlestir();
        log.push(format!("✓ {etiket} dosyalar işlem öncesi hâline döndü"));
        return (log.join("\n"), None);
    };

    let sonuc = match denetle(proje) {
        Ok(s) => s,
        Err(e) => {
            log.push(format!("✗ {etiket} {e}"));
            log.push(uygulanan.geri_al(&format!("{etiket} derleme denetlenemedi")));
            return (log.join("\n"), None);
        }
    };
    let (uyarilar, deneme) = (plan.uyarilari_temizle(), plan.deneme());
    let surer = deneme < MAX_ONARIM_DENEMESI;
    let sonraki = if sonuc.basarili {
        uygulanan.kesinlestir();
        log.push(format!(
            "✓ [DERLE] proje derleniyor ({} uyarı)",
            sonuc.uyarilar.len()
        ));
        if plan.tur() == PlanTuru::Refaktor {
            log.push(REFAKTOR_BASARI.into());
        }
        // Değişiklik kalıcı; kalan uyarılar için ayrı bir öneri.
        (uyarilar && surer)
            .then(|| onarim_plani(&sonuc.uyarilar, proje, &[], PlanTuru::Onarim, &mut log))
            .flatten()
    } else {
        log.push(derlenmedi_satiri(&sonuc));
        let sonraki = if surer {
            onarim_plani(&sonuc.hatalar, proje, plan.dosyalar(), plan.tur(), &mut log)
        } else {
            None
        };
        log.push(uygulanan.geri_al(&format!("{etiket} derleme temiz bitmedi")));
        if sonraki.is_some() {
            log.push(format!(
                "▸ [DERLE] genişletilmiş öneri onayını bekliyor (deneme {}/{MAX_ONARIM_DENEMESI})",
                deneme + 1
            ));
        }
        sonraki
    };
    (
        log.join("\n"),
        sonraki.map(|p| p.onarim_ayari(uyarilar, deneme + 1)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    #[test]
    fn test_json_ayikla_bos() {
        let (h, u) = json_mesajlari_ayikla("");
        assert!(h.is_empty());
        assert!(u.is_empty());
    }

    /// rustc, eksik `;` için önce sonraki satırı, sonra asıl (birincil) yeri bildirir.
    #[test]
    fn hata_satiri_birincil_araliktan_alinir() {
        let satir = r#"{"reason":"compiler-message","message":{"level":"error","message":"expected `;`, found keyword `let`","spans":[{"file_name":"src/main.rs","line_start":3,"is_primary":false},{"file_name":"src/main.rs","line_start":2,"is_primary":true}]}}"#;
        let (h, _) = json_mesajlari_ayikla(satir);
        assert_eq!((h.len(), h[0].satir), (1, 2));
    }

    fn mesaj(dosya: &Path, satir: u32, mesaj: &str) -> DerlemeHatasi {
        DerlemeHatasi {
            dosya: dosya.to_string_lossy().into_owned(),
            satir,
            mesaj: mesaj.into(),
            seviye: "error".into(),
        }
    }

    fn sonuc(hatalar: Vec<DerlemeHatasi>, uyarilar: Vec<DerlemeHatasi>) -> CargoCheckSonuc {
        CargoCheckSonuc {
            basarili: hatalar.is_empty(),
            ham_cikti: String::new(),
            hatalar,
            uyarilar,
        }
    }

    #[test]
    fn duzeltme_satir_sonlarini_korur() {
        let h = |satir, m| mesaj(Path::new("a.rs"), satir, m);
        let (m, _) = hata_duzelt(
            "fn a() {\r\n    let x = 1\r\n}\r\n",
            &h(2, "expected `;`, found `}`"),
        )
        .unwrap();
        assert_eq!(m, "fn a() {\r\n    let x = 1;\r\n}\r\n");
        let (m, _) = hata_duzelt(
            "fn a() {\r\n",
            &h(1, "this file contains an unclosed delimiter"),
        )
        .unwrap();
        assert_eq!(m, "fn a() {\r\n}\r\n");
        assert!(hata_duzelt("fn a() {\r\n", &h(9, "expected `;`")).is_err());
        assert!(hata_duzelt("fn a() {\r\n", &h(0, "expected `;`")).is_err());
    }

    /// Öneri aşaması diske yazmaz; onaylanan fark aynen uygulanır. İlk düzeltme yeni bir hata
    /// açığa çıkarırsa dosya özgün hâline döner ve ikinci öneri iki düzeltmeyi birden taşır.
    #[test]
    fn onarim_once_onerilir_derlenmezse_geri_alinir_ve_genisletilir() {
        let yol = guvenlik::test_ortami().join("onarim_oneri.rs");
        let ozgun = "let x = 1\nlet y = 2\n";
        fs::write(&yol, ozgun).unwrap();
        let oku = || fs::read_to_string(&yol).unwrap();
        let noktali = |satir| mesaj(&yol, satir, "expected `;`");

        let (log, plan) = onarim_oner_ic(".", false, |_| Ok(sonuc(vec![noktali(1)], vec![])));
        let plan = plan.expect("öneri");
        assert_eq!(oku(), ozgun, "öneri aşaması yazmamalı");
        assert!(log.contains("hiçbir dosya değiştirilmedi"), "{log}");
        assert!(
            plan.fark().contains("-let x = 1\n+let x = 1;\n"),
            "{}",
            plan.fark()
        );

        let (log, ikinci) = degisikligi_uygula_ic(&plan, |_| {
            assert_eq!(oku(), "let x = 1;\nlet y = 2\n");
            Ok(sonuc(vec![noktali(2)], vec![]))
        });
        assert!(log.contains("geri alındı"), "{log}");
        assert_eq!(oku(), ozgun);

        let ikinci = ikinci.expect("genişletilmiş öneri");
        assert_eq!(ikinci.deneme(), 2);
        let (log, kalan) = degisikligi_uygula_ic(&ikinci, |_| Ok(sonuc(vec![], vec![])));
        assert!(log.contains("✓ [DERLE]") && kalan.is_none(), "{log}");
        assert_eq!(oku(), "let x = 1;\nlet y = 2;\n");
    }

    #[test]
    fn duzeltilemeyen_hata_ve_denetim_hatasi_oneri_uretmez() {
        let yol = guvenlik::test_ortami().join("onarim_yok.rs");
        fs::write(&yol, "let x = 1\n").unwrap();
        let (log, plan) = onarim_oner_ic(".", false, |_| {
            Ok(sonuc(vec![mesaj(&yol, 1, "mismatched types")], vec![]))
        });
        assert!(plan.is_none() && log.contains("manuel müdahale"), "{log}");

        let (_, plan) = onarim_oner_ic(".", false, |_| {
            Ok(sonuc(vec![mesaj(&yol, 1, "expected `;`")], vec![]))
        });
        // cargo sonradan çalışmazsa yazılan geri alınır.
        let (log, sonraki) =
            degisikligi_uygula_ic(&plan.unwrap(), |_| Err("cargo çalıştırılamadı".into()));
        assert!(
            log.contains("cargo çalıştırılamadı") && log.contains("geri alındı"),
            "{log}"
        );
        assert!(sonraki.is_none());
        assert_eq!(fs::read_to_string(&yol).unwrap(), "let x = 1\n");
    }

    /// Yalnız uyarı varsa proje derlenir: öneri ancak istenirse çıkar, uygulanan korunur.
    #[test]
    fn uyari_onarimi_istenince_onerilir_ve_korunur() {
        let yol = guvenlik::test_ortami().join("onarim_uyari.rs");
        fs::write(&yol, "use a::b;\nuse c::d;\n").unwrap();
        let uyari = |satir| mesaj(&yol, satir, "unused import: `x`");
        let denetle = |_: &str| Ok(sonuc(vec![], vec![uyari(1)]));
        assert!(onarim_oner_ic(".", false, denetle).1.is_none());
        let (log, plan) = onarim_oner_ic(".", true, denetle);
        assert!(!log.contains('✗'), "{log}");
        let (_, kalan) =
            degisikligi_uygula_ic(&plan.unwrap(), |_| Ok(sonuc(vec![], vec![uyari(2)])));
        assert!(kalan.is_some());
        assert_eq!(
            fs::read_to_string(&yol).unwrap(),
            "// TÜRK otomatik: use a::b;\nuse c::d;\n"
        );
    }

    /// Çalışma kökü dışındaki dosya (ör. bağımlılığın kaynağı) için öneri üretilmez.
    #[test]
    fn kok_disindaki_hata_onerilmez() {
        guvenlik::test_ortami();
        let yol = std::env::temp_dir().join("turk_onarim_kok_disi.rs");
        fs::write(&yol, "let x = 1\n").unwrap();
        let (_, plan) = onarim_oner_ic(".", false, |_| {
            Ok(sonuc(vec![mesaj(&yol, 1, "expected `;`")], vec![]))
        });
        assert!(plan.is_none());
        let _ = fs::remove_file(yol);
    }
}
