//! Onaylanacak dosya değişikliği: önizleme, uygulama, geri alma ve çökme kurtarması.
//!
//! Refaktör ve otomatik onarım dosyaya doğrudan yazmaz. Önce bellekte bir
//! [`DegisiklikPlani`] kurar; onay penceresi planın farkını gösterir, onaydan sonra
//! [`uygula`] yalnız o planı yazar. Onaylanan metin ile yazılan metin aynı değerdir.
//!
//! - Dosya önizlemeden sonra değiştiyse hiçbir şey yazılmaz.
//! - Proje derlenmezse yazılanlar geri alınır. Arada başkasının değiştirdiği dosya ezilmez.
//! - İlk yazmadan önce diske bir geri alma günlüğü konur ve iş bitince silinir. Kokpit arada
//!   kapanırsa günlük kalır; sonraki açılışta [`yarim_kalan`] geri alma planını verir.

use super::guvenlik;
use super::kod_ustasi::dosya_yaz;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Farkta değişen satırların çevresinde gösterilen değişmemiş satır sayısı.
const BAGLAM: usize = 3;
/// Satır eşleştirme tablosunun en fazla göz sayısı; daha büyük değişiklikte aradaki satırların
/// hepsi silinip yeniden eklenmiş gösterilir (fark yine eksiksizdir).
const ESLESTIRME_SINIRI: usize = 4_000_000;

/// Planı kim kurdu?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanTuru {
    Refaktor,
    Onarim,
    /// Yarım kalmış bir işlemin geri alınması.
    Kurtarma,
}

/// Tek dosyanın önizleme anındaki ve onaydan sonraki içeriği.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DosyaDegisikligi {
    pub(crate) yol: PathBuf,
    pub(crate) eski: String,
    pub(crate) yeni: String,
}

/// Onaya sunulan değişmez değişiklik planı.
#[derive(Debug, Clone)]
pub struct DegisiklikPlani {
    tur: PlanTuru,
    /// Kısa ad: «Refaktör: src/main.rs»; geri alma günlüğünde de bu yazar.
    ad: String,
    ozet: String,
    fark: String,
    dosyalar: Vec<DosyaDegisikligi>,
    /// Uygulamadan sonra denetlenecek proje; `None` ise derleme yapılmaz.
    proje: Option<String>,
    uyarilari_temizle: bool,
    deneme: usize,
    /// Kurtarma planının kapatacağı günlük.
    gunluk: Option<PathBuf>,
}

impl DegisiklikPlani {
    /// Değişmeyen dosyaları atar; geriye değişiklik kalmıyorsa `None`.
    pub(crate) fn yeni(
        tur: PlanTuru,
        ad: String,
        aciklama: &str,
        dosyalar: Vec<DosyaDegisikligi>,
        proje: Option<String>,
    ) -> Option<Self> {
        let dosyalar: Vec<_> = dosyalar.into_iter().filter(|d| d.eski != d.yeni).collect();
        if dosyalar.is_empty() {
            return None;
        }
        let (mut fark, mut eklenen, mut silinen) = (String::new(), 0, 0);
        for d in &dosyalar {
            let (metin, e, s) = dosya_farki(d);
            fark.push_str(&metin);
            eklenen += e;
            silinen += s;
        }
        let ozet = format!(
            "{ad} — {aciklama} ({} dosya, +{eklenen} −{silinen} satır)",
            dosyalar.len()
        );
        Some(Self {
            tur,
            ad,
            ozet,
            fark,
            dosyalar,
            proje,
            uyarilari_temizle: false,
            deneme: 1,
            gunluk: None,
        })
    }

    pub(crate) fn onarim_ayari(mut self, uyarilari_temizle: bool, deneme: usize) -> Self {
        self.uyarilari_temizle = uyarilari_temizle;
        self.deneme = deneme;
        self
    }

    pub fn ozet(&self) -> &str {
        &self.ozet
    }

    /// Onay penceresinde gösterilen fark.
    pub fn fark(&self) -> &str {
        &self.fark
    }

    pub(crate) fn tur(&self) -> PlanTuru {
        self.tur
    }

    pub(crate) fn dosyalar(&self) -> &[DosyaDegisikligi] {
        &self.dosyalar
    }

    pub(crate) fn proje(&self) -> Option<&str> {
        self.proje.as_deref()
    }

    pub(crate) fn uyarilari_temizle(&self) -> bool {
        self.uyarilari_temizle
    }

    pub(crate) fn deneme(&self) -> usize {
        self.deneme
    }

    /// Kullanıcı kurtarmayı reddetti: dosyalar olduğu gibi kalır, günlük kapanır.
    pub(crate) fn kurtarmadan_vazgec(&self) {
        if let Some(g) = &self.gunluk {
            guvenlik::denetim_kaydet("kurtarma_reddedildi", "degisiklik", &self.ozet);
            gunluk_sil(g);
        }
    }
}

// ── Fark ───────────────────────────────────────────────────────────────────────

/// Dosyanın birleşik (unified) farkı, eklenen ve silinen satır sayısı.
fn dosya_farki(d: &DosyaDegisikligi) -> (String, usize, usize) {
    let crlf = |m: &str| m.contains('\n') && m.matches('\n').count() == m.matches("\r\n").count();
    // Dosyanın tamamı CRLF ise satır başları tek notla belirtilir; karışıksa her satırda
    // görünür kalır (onay penceresi `\r`yi işaretler).
    let crlf_mi = crlf(&d.eski) && crlf(&d.yeni);
    let eski: Vec<&str> = d.eski.split_inclusive('\n').collect();
    let yeni: Vec<&str> = d.yeni.split_inclusive('\n').collect();
    let adimlar = satir_farki(&eski, &yeni);

    // Addaki satır sonu farkın satırlarını taklit edemesin.
    let ad = d.yol.display().to_string().replace('\n', "‹U+000A›");
    let mut m = format!("─── {ad}");
    if crlf_mi {
        m.push_str(" (satır sonu: CRLF)");
    }
    m.push('\n');
    let satir_yaz = |m: &mut String, isaret: char, s: &str| {
        m.push(isaret);
        let govde = s.strip_suffix('\n').unwrap_or(s);
        let govde = if crlf_mi {
            govde.strip_suffix('\r').unwrap_or(govde)
        } else {
            govde
        };
        m.push_str(govde);
        m.push('\n');
        if !s.ends_with('\n') {
            m.push_str("\\ Dosya sonunda satır sonu yok\n");
        }
    };

    let degisen: Vec<usize> = (0..adimlar.len())
        .filter(|&i| adimlar[i].0 != ' ')
        .collect();
    let eklenen = adimlar.iter().filter(|a| a.0 == '+').count();
    let silinen = adimlar.iter().filter(|a| a.0 == '-').count();
    let mut k = 0;
    while k < degisen.len() {
        // Aralarında en fazla iki bağlam kadar satır olan değişiklikler tek blokta toplanır.
        let bas = degisen[k].saturating_sub(BAGLAM);
        let mut son = degisen[k];
        while k < degisen.len() && degisen[k] <= son + 2 * BAGLAM + 1 {
            son = degisen[k];
            k += 1;
        }
        let son = (son + BAGLAM + 1).min(adimlar.len());
        let (e0, y0) = (adimlar[bas].1, adimlar[bas].2);
        let sayi = |isaret| adimlar[bas..son].iter().filter(|a| a.0 != isaret).count();
        let _ = writeln!(
            m,
            "@@ -{},{} +{},{} @@",
            e0 + 1,
            sayi('+'),
            y0 + 1,
            sayi('-')
        );
        for &(isaret, e, y) in &adimlar[bas..son] {
            satir_yaz(
                &mut m,
                isaret,
                if isaret == '+' { yeni[y] } else { eski[e] },
            );
        }
    }
    (m, eklenen, silinen)
}

/// Satır adımları: (`' '` | `'-'` | `'+'`, eski dizin, yeni dizin). En uzun ortak alt dizi.
fn satir_farki(eski: &[&str], yeni: &[&str]) -> Vec<(char, usize, usize)> {
    let on = eski.iter().zip(yeni).take_while(|(a, b)| a == b).count();
    let arka = eski[on..]
        .iter()
        .rev()
        .zip(yeni[on..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let (e, y) = (&eski[on..eski.len() - arka], &yeni[on..yeni.len() - arka]);
    let mut v: Vec<(char, usize, usize)> = (0..on).map(|i| (' ', i, i)).collect();

    let (mut i, mut j) = (0, 0);
    let genislik = y.len() + 1;
    if (e.len() + 1).saturating_mul(genislik) <= ESLESTIRME_SINIRI {
        let mut t = vec![0u32; (e.len() + 1) * genislik];
        for a in (0..e.len()).rev() {
            for b in (0..y.len()).rev() {
                t[a * genislik + b] = if e[a] == y[b] {
                    t[(a + 1) * genislik + b + 1] + 1
                } else {
                    t[(a + 1) * genislik + b].max(t[a * genislik + b + 1])
                };
            }
        }
        while i < e.len() && j < y.len() {
            if e[i] == y[j] {
                v.push((' ', on + i, on + j));
                i += 1;
                j += 1;
            } else if t[(i + 1) * genislik + j] >= t[i * genislik + j + 1] {
                v.push(('-', on + i, on + j));
                i += 1;
            } else {
                v.push(('+', on + i, on + j));
                j += 1;
            }
        }
    }
    v.extend((i..e.len()).map(|a| ('-', on + a, on + j)));
    v.extend((j..y.len()).map(|b| ('+', on + e.len(), on + b)));
    v.extend((0..arka).map(|a| (' ', on + e.len() + a, on + y.len() + a)));
    v
}

// ── Uygulama ───────────────────────────────────────────────────────────────────

/// Uygulanmış ama henüz kesinleşmemiş değişiklik. [`Uygulanan::kesinlestir`] çağrılmadan
/// düşerse (hata, panik) yazılanlar geri alınır.
pub(crate) struct Uygulanan {
    dosyalar: Vec<DosyaDegisikligi>,
    gunluk: Option<Gunluk>,
    bitti: bool,
}

/// Planı diske yazar. Önizlemeden sonra değişmiş ya da çalışma kökü dışında bir dosya varsa
/// hiçbir dosyaya dokunmaz.
pub(crate) fn uygula(plan: &DegisiklikPlani) -> Result<Uygulanan, String> {
    uygula_ic(plan, &gunluk_dizini())
}

fn uygula_ic(plan: &DegisiklikPlani, dizin: &Path) -> Result<Uygulanan, String> {
    for d in &plan.dosyalar {
        guvenlik::yazma_yolu_dogrula(&d.yol)?;
        if !icerik_ayni(&d.yol, &d.eski) {
            return Err(format!(
                "{} önizlemeden sonra değişmiş; hiçbir dosya yazılmadı. İsteği yeniden ver.",
                d.yol.display()
            ));
        }
    }
    // Kurtarmanın kendi günlüğü zaten diskte; yarıda kalırsa sonraki açılışta yeniden sorulur.
    let gunluk = match plan.tur {
        PlanTuru::Kurtarma => None,
        _ => Some(Gunluk::ac(dizin, &plan.ad, &plan.dosyalar)?),
    };
    let mut u = Uygulanan {
        dosyalar: Vec::new(),
        gunluk,
        bitti: false,
    };
    for d in &plan.dosyalar {
        // Yazma yarıda hata verirse bu dosya da geri alma listesindedir.
        u.dosyalar.push(d.clone());
        if let Err(e) = dosya_yaz(&d.yol.to_string_lossy(), &d.yeni) {
            return Err(format!("{e}\n{}", u.geri_al("yazma yarıda kaldı")));
        }
    }
    if let Some(g) = &plan.gunluk {
        u.bitti = true;
        gunluk_sil(g);
    }
    Ok(u)
}

impl Uygulanan {
    /// Değişiklikler kalıcı: günlük silinir.
    pub(crate) fn kesinlestir(mut self) {
        self.bitti = true;
        if let Some(g) = self.gunluk.take() {
            g.kapat();
        }
    }

    /// Yazılanları geri alır ve sonucu tek satırda anlatır.
    pub(crate) fn geri_al(mut self, neden: &str) -> String {
        self.geri_al_ic(neden)
    }

    fn geri_al_ic(&mut self, neden: &str) -> String {
        self.bitti = true;
        let (mut geri, mut kalan) = (Vec::new(), Vec::new());
        for d in self.dosyalar.iter().rev() {
            let ad = d.yol.display().to_string();
            if icerik_ayni(&d.yol, &d.eski) {
                continue;
            }
            // Arada başka biri (ör. düzenleyici) yazdıysa onun değişikliği ezilmez.
            let sonuc = if icerik_ayni(&d.yol, &d.yeni) {
                guvenlik::yazma_yolu_dogrula(&d.yol).and_then(|p| {
                    guvenlik::atomik_yaz(&p, d.eski.as_bytes()).map_err(|e| e.to_string())
                })
            } else {
                Err("bu sırada değiştirilmiş, dokunulmadı".into())
            };
            match sonuc {
                Ok(()) => {
                    guvenlik::denetim_kaydet("geri_alindi", "degisiklik", &ad);
                    geri.push(ad);
                }
                Err(e) => {
                    let e = format!("{ad}: {e}");
                    guvenlik::denetim_kaydet("geri_alma_hatasi", "degisiklik", &e);
                    kalan.push(e);
                }
            }
        }
        if kalan.is_empty() {
            if let Some(g) = self.gunluk.take() {
                g.kapat();
            }
            if geri.is_empty() {
                return format!("✗ {neden}; hiçbir dosya değiştirilmedi.");
            }
            return format!("✗ {neden}; değişiklikler geri alındı: {}", geri.join(", "));
        }
        // Günlük diskte kalır: geri yüklenemeyenler sonraki açılışta yeniden denenir.
        format!(
            "✗ {neden}; GERİ ALMA TAMAMLANAMADI: {}. Özgün dosyalar: {}",
            kalan.join("; "),
            guvenlik::ayar().yedek_dizini.display()
        )
    }
}

impl Drop for Uygulanan {
    fn drop(&mut self) {
        if !self.bitti {
            // Önce geri al: `log` kapalıysa makronun içindeki ifade hiç çalışmaz.
            let rapor = self.geri_al_ic("işlem yarıda kaldı");
            log::warn!("{rapor}");
        }
    }
}

fn icerik_ayni(yol: &Path, icerik: &str) -> bool {
    fs::read(yol).is_ok_and(|b| b == icerik.as_bytes())
}

// ── Geri alma günlüğü ──────────────────────────────────────────────────────────

/// Günlüğün dizinindeki dosya: bu dosya varsa işlem başlamış ve bitmemiştir.
const GUNLUK_DOSYASI: &str = "gunluk.json";
/// Süren işlem bu dosyayı kilitli tutar; süreç kapanınca işletim sistemi kilidi bırakır.
/// Böylece ikinci bir Kokpit, birincinin süren işlemini yarım kalmış sanmaz.
const KILIT_DOSYASI: &str = "kilit";

#[derive(Serialize, Deserialize)]
struct GunlukKaydi {
    zaman: String,
    islem: String,
    /// `i`. dosyanın özgün hâli `i.eski`, işlemin yazdığı hâli `i.yeni` dosyasındadır.
    dosyalar: Vec<PathBuf>,
}

struct Gunluk {
    dizin: PathBuf,
    kilit: fs::File,
}

fn gunluk_dizini() -> PathBuf {
    guvenlik::ayar().yedek_dizini.join("yarim_islemler")
}

impl Gunluk {
    /// Günlüğü yazar; `gunluk.json` en son konur, o yoksa işlem hiç başlamamıştır.
    fn ac(ust: &Path, islem: &str, dosyalar: &[DosyaDegisikligi]) -> Result<Self, String> {
        static SAYAC: AtomicU64 = AtomicU64::new(0);
        let simdi = chrono::Local::now();
        let dizin = ust.join(format!(
            "{}-{}-{}",
            simdi.format("%Y%m%d-%H%M%S%.3f"),
            std::process::id(),
            SAYAC.fetch_add(1, Ordering::Relaxed)
        ));
        let yaz = || -> std::io::Result<fs::File> {
            fs::create_dir_all(&dizin)?;
            let kilit = fs::File::create(dizin.join(KILIT_DOSYASI))?;
            kilit.lock()?;
            for (i, d) in dosyalar.iter().enumerate() {
                guvenlik::atomik_yaz(&dizin.join(format!("{i}.eski")), d.eski.as_bytes())?;
                guvenlik::atomik_yaz(&dizin.join(format!("{i}.yeni")), d.yeni.as_bytes())?;
            }
            let kayit = GunlukKaydi {
                zaman: simdi.format("%d.%m.%Y %H:%M").to_string(),
                islem: islem.into(),
                dosyalar: dosyalar.iter().map(|d| d.yol.clone()).collect(),
            };
            guvenlik::atomik_yaz(&dizin.join(GUNLUK_DOSYASI), &serde_json::to_vec(&kayit)?)?;
            Ok(kilit)
        };
        match yaz() {
            Ok(kilit) => Ok(Self { dizin, kilit }),
            Err(e) => {
                gunluk_sil(&dizin);
                Err(format!(
                    "Geri alma günlüğü yazılamadı ({}): {e}. Hiçbir dosya değiştirilmedi.",
                    dizin.display()
                ))
            }
        }
    }

    fn kapat(self) {
        // Windows'ta açık dosya silinemez; önce kilit bırakılır.
        let _ = fs::remove_file(self.dizin.join(GUNLUK_DOSYASI));
        drop(self.kilit);
        gunluk_sil(&self.dizin);
    }
}

/// Günlük dizinini siler; önce `gunluk.json` gider, yarıda kalsa da günlük kapalı sayılır.
fn gunluk_sil(dizin: &Path) {
    let _ = fs::remove_file(dizin.join(GUNLUK_DOSYASI));
    if let Err(e) = fs::remove_dir_all(dizin) {
        log::warn!("geri alma günlüğü silinemedi ({}): {e}", dizin.display());
    }
}

/// Önceki oturumda yarım kalmış ilk işlemin geri alma planı; yoksa `None`.
///
/// Yalnız işlemin yazdığı hâlde duran dosyalar geri alınır. Sonradan düzenlenmiş dosyaya
/// dokunulmaz ve özette adı geçer.
pub(crate) fn yarim_kalan() -> Option<DegisiklikPlani> {
    yarim_kalan_ic(&gunluk_dizini())
}

fn yarim_kalan_ic(ust: &Path) -> Option<DegisiklikPlani> {
    let mut dizinler: Vec<PathBuf> = fs::read_dir(ust)
        .ok()?
        .flatten()
        .map(|g| g.path())
        .filter(|p| p.join(GUNLUK_DOSYASI).is_file())
        .collect();
    dizinler.sort();
    dizinler.iter().find_map(|d| {
        let suruyor = fs::File::open(d.join(KILIT_DOSYASI))
            .is_ok_and(|k| matches!(k.try_lock(), Err(fs::TryLockError::WouldBlock)));
        if suruyor {
            return None;
        }
        match kurtarma_plani(d) {
            Ok(Some(p)) => Some(p),
            Ok(None) => {
                gunluk_sil(d);
                None
            }
            Err(e) => {
                // Okunamayan günlük silinmez; özgün dosyalar içinde olabilir.
                log::warn!("yarım kalan işlem okunamadı ({}): {e}", d.display());
                guvenlik::denetim_kaydet(
                    "kurtarma_hatasi",
                    "degisiklik",
                    &format!("{}: {e}", d.display()),
                );
                None
            }
        }
    })
}

fn kurtarma_plani(dizin: &Path) -> Result<Option<DegisiklikPlani>, String> {
    let oku = |ad: &str| fs::read_to_string(dizin.join(ad)).map_err(|e| format!("{ad}: {e}"));
    let kayit: GunlukKaydi =
        serde_json::from_str(&oku(GUNLUK_DOSYASI)?).map_err(|e| e.to_string())?;
    let (mut dosyalar, mut degismis) = (Vec::new(), Vec::new());
    for (i, yol) in kayit.dosyalar.iter().enumerate() {
        let (ozgun, yazilan) = (oku(&format!("{i}.eski"))?, oku(&format!("{i}.yeni"))?);
        if icerik_ayni(yol, &yazilan) {
            dosyalar.push(DosyaDegisikligi {
                yol: yol.clone(),
                eski: yazilan,
                yeni: ozgun,
            });
        } else if !icerik_ayni(yol, &ozgun) {
            degismis.push(yol.display().to_string());
        }
    }
    let mut aciklama = "reddedersen dosyalar şimdiki hâliyle kalır".to_string();
    if !degismis.is_empty() {
        let _ = write!(
            aciklama,
            "; sonradan değiştiği için dokunulmayacak: {}",
            degismis.join(", ")
        );
    }
    Ok(DegisiklikPlani::yeni(
        PlanTuru::Kurtarma,
        format!(
            "Yarım kalan işlemi geri al: {} ({})",
            kayit.islem, kayit.zaman
        ),
        &aciklama,
        dosyalar,
        None,
    )
    .map(|mut p| {
        p.gunluk = Some(dizin.to_path_buf());
        p
    }))
}

/// Testler için çökme taklidi: süreç ölünce ne geri alma ne günlük kapatma çalışır, yalnız
/// kilit bırakılır.
#[cfg(test)]
pub(crate) fn cok(mut u: Uygulanan) {
    u.bitti = true;
    drop(u.gunluk.take().map(|g| g.kilit));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(yol: &Path, eski: &str, yeni: &str) -> DosyaDegisikligi {
        DosyaDegisikligi {
            yol: yol.to_path_buf(),
            eski: eski.into(),
            yeni: yeni.into(),
        }
    }

    /// Her test kendi dizininde: dosyalar ve geri alma günlüğü öteki testlerle karışmaz.
    fn ortam(ad: &str) -> (PathBuf, PathBuf) {
        let kok = guvenlik::test_ortami().join(format!("degisiklik_{ad}"));
        let _ = fs::remove_dir_all(&kok);
        fs::create_dir_all(&kok).unwrap();
        let gunluk = kok.join("gunluk");
        (kok, gunluk)
    }

    fn iki_dosya(ad: &str) -> (PathBuf, PathBuf, PathBuf, DegisiklikPlani) {
        let (kok, gunluk) = ortam(ad);
        let (a, b) = (kok.join("a.rs"), kok.join("b.rs"));
        fs::write(&a, "bir\n").unwrap();
        fs::write(&b, "iki\n").unwrap();
        let plan = DegisiklikPlani::yeni(
            PlanTuru::Refaktor,
            "deneme".into(),
            "test",
            vec![d(&a, "bir\n", "bir\nek\n"), d(&b, "iki\n", "")],
            None,
        )
        .unwrap();
        (a, b, gunluk, plan)
    }

    fn oku(p: &Path) -> String {
        fs::read_to_string(p).unwrap()
    }

    #[test]
    fn fark_ekleme_silme_ve_baglam_gosterir() {
        let yol = Path::new("x.rs");
        let eski: String = (1..=12).map(|i| format!("s{i}\n")).collect();
        let yeni = eski.replace("s6\n", "s6\nyeni\n").replace("s12\n", "s12");
        let (m, e, s) = dosya_farki(&d(yol, &eski, &yeni));
        assert_eq!((e, s), (2, 1));
        assert_eq!(
            m,
            "─── x.rs\n@@ -4,9 +4,10 @@\n s4\n s5\n s6\n+yeni\n s7\n s8\n s9\n s10\n s11\n\
             -s12\n+s12\n\\ Dosya sonunda satır sonu yok\n"
        );
        // CRLF tek notla belirtilir; yalnız satır sonu değişirse fark boş kalmaz.
        let (m, ..) = dosya_farki(&d(yol, "a\r\nb\r\n", "a\r\nx\r\nb\r\n"));
        assert_eq!(
            m,
            "─── x.rs (satır sonu: CRLF)\n@@ -1,2 +1,3 @@\n a\n+x\n b\n"
        );
        let (m, e, s) = dosya_farki(&d(yol, "a\r\n", "a\n"));
        assert_eq!((e, s), (1, 1));
        assert!(m.contains("-a\r\n+a\n"), "{m:?}");
    }

    /// Farkın adımları hem eski hem yeni metni eksiksiz verir; sınır aşılınca da.
    #[test]
    fn fark_adimlari_iki_metni_de_kurar() {
        let uzun_a: Vec<String> = (0..2500).map(|i| format!("a{i}")).collect();
        let uzun_b: Vec<String> = (0..2500).map(|i| format!("b{}", i / 2)).collect();
        let c = |v: &[String]| -> Vec<String> { v.to_vec() };
        let s = |m: &str| -> Vec<String> { m.chars().map(String::from).collect() };
        for (e, y) in [
            (s("abcabba"), s("cbabac")),
            (s(""), s("ab")),
            (s("ab"), s("")),
            (s("xaay"), s("xay")),
            (c(&uzun_a), c(&uzun_b)),
        ] {
            let (e, y): (Vec<&str>, Vec<&str>) = (
                e.iter().map(String::as_str).collect(),
                y.iter().map(String::as_str).collect(),
            );
            let adim = satir_farki(&e, &y);
            let kur_e: Vec<&str> = adim.iter().filter(|a| a.0 != '+').map(|a| e[a.1]).collect();
            let kur_y: Vec<&str> = adim.iter().filter(|a| a.0 != '-').map(|a| y[a.2]).collect();
            assert_eq!((kur_e, kur_y), (e, y));
        }
    }

    #[test]
    fn onaylanan_plan_bayt_bayt_yazilir_ve_gunluk_kapanir() {
        let (a, b, gunluk, plan) = iki_dosya("uygula");
        let u = uygula_ic(&plan, &gunluk).unwrap();
        assert_eq!((oku(&a).as_str(), oku(&b).as_str()), ("bir\nek\n", ""));
        // İşlem sürerken günlük kilitlidir, yarım kalmış sayılmaz.
        assert_eq!(fs::read_dir(&gunluk).unwrap().count(), 1);
        assert!(yarim_kalan_ic(&gunluk).is_none());
        u.kesinlestir();
        assert_eq!(fs::read_dir(&gunluk).unwrap().count(), 0);
        assert_eq!(oku(&a), "bir\nek\n");
    }

    #[test]
    fn onizlemeden_sonra_degisen_dosyada_hicbir_sey_yazilmaz() {
        let (a, b, gunluk, plan) = iki_dosya("bayat");
        fs::write(&b, "elle\n").unwrap();
        let e = uygula_ic(&plan, &gunluk).err().unwrap();
        assert!(e.contains("önizlemeden sonra değişmiş"), "{e}");
        assert_eq!((oku(&a).as_str(), oku(&b).as_str()), ("bir\n", "elle\n"));
        assert!(!gunluk.exists());
    }

    #[test]
    fn kok_disindaki_dosya_yazilmaz() {
        let (_, gunluk) = ortam("kok");
        let disari = std::env::temp_dir().join("turk_degisiklik_kok_disi.rs");
        fs::write(&disari, "x\n").unwrap();
        let plan = DegisiklikPlani::yeni(
            PlanTuru::Onarim,
            "deneme".into(),
            "test",
            vec![d(&disari, "x\n", "y\n")],
            None,
        )
        .unwrap();
        assert!(uygula_ic(&plan, &gunluk).is_err());
        assert_eq!(oku(&disari), "x\n");
        let _ = fs::remove_file(disari);
    }

    #[test]
    fn geri_alma_disaridan_degisen_dosyayi_ezmez() {
        let (a, b, gunluk, plan) = iki_dosya("disaridan");
        let u = uygula_ic(&plan, &gunluk).unwrap();
        fs::write(&a, "düzenleyici yazdı\n").unwrap();
        let rapor = u.geri_al("derlenmedi");
        assert!(rapor.contains("GERİ ALMA TAMAMLANAMADI"), "{rapor}");
        assert_eq!(oku(&a), "düzenleyici yazdı\n");
        assert_eq!(oku(&b), "iki\n");
    }

    #[test]
    fn panikte_geri_alinir() {
        let (a, b, gunluk, plan) = iki_dosya("panik");
        let sonuc = std::panic::catch_unwind(|| {
            let _u = uygula_ic(&plan, &gunluk).unwrap();
            panic!("derleme adımı panikledi");
        });
        assert!(sonuc.is_err());
        assert_eq!((oku(&a).as_str(), oku(&b).as_str()), ("bir\n", "iki\n"));
        assert_eq!(fs::read_dir(&gunluk).unwrap().count(), 0);
    }

    #[test]
    fn cokme_sonrasi_kurtarma_ozgun_baytlara_dondurur() {
        let (a, b, gunluk, plan) = iki_dosya("cokme");
        cok(uygula_ic(&plan, &gunluk).unwrap());
        assert_eq!(oku(&a), "bir\nek\n");

        let kurtarma = yarim_kalan_ic(&gunluk).expect("yarım işlem bulunur");
        assert_eq!(kurtarma.tur(), PlanTuru::Kurtarma);
        assert!(kurtarma.ozet().contains("deneme"), "{}", kurtarma.ozet());
        assert!(kurtarma.fark().contains("-ek"), "{}", kurtarma.fark());
        uygula_ic(&kurtarma, &gunluk).unwrap().kesinlestir();
        assert_eq!((oku(&a).as_str(), oku(&b).as_str()), ("bir\n", "iki\n"));
        assert!(yarim_kalan_ic(&gunluk).is_none());
        assert_eq!(fs::read_dir(&gunluk).unwrap().count(), 0);
    }

    #[test]
    fn kurtarma_sonradan_duzenlenen_dosyaya_dokunmaz_ve_reddedilince_sormaz() {
        let (a, b, gunluk, plan) = iki_dosya("kurtarma_ret");
        cok(uygula_ic(&plan, &gunluk).unwrap());
        fs::write(&a, "sonradan\n").unwrap();
        let kurtarma = yarim_kalan_ic(&gunluk).unwrap();
        assert_eq!(kurtarma.dosyalar().len(), 1);
        assert!(kurtarma.ozet().contains("dokunulmayacak"));
        kurtarma.kurtarmadan_vazgec();
        assert!(yarim_kalan_ic(&gunluk).is_none());
        assert_eq!((oku(&a).as_str(), oku(&b).as_str()), ("sonradan\n", ""));
    }

    #[test]
    fn bozuk_gunluk_silinmez() {
        let (_, gunluk) = ortam("bozuk");
        let dizin = gunluk.join("1");
        fs::create_dir_all(&dizin).unwrap();
        fs::write(dizin.join(GUNLUK_DOSYASI), "{bozuk").unwrap();
        fs::write(dizin.join("0.eski"), "özgün").unwrap();
        assert!(yarim_kalan_ic(&gunluk).is_none());
        assert_eq!(oku(&dizin.join("0.eski")), "özgün");
    }
}
