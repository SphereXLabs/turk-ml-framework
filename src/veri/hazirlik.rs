//! Verinin modele verilmeden önceki hazırlığı: özellik ve hedef ölçekleme, sınıf adları.
//!
//! Ölçek yalnız eğitim satırlarından öğrenilir (doğrulama verisi eğitime sızmaz) ve modelle
//! birlikte saklanır: `tahmin([[120, 3]])` ham birimlerle çağrılır, sonuç da hedefin kendi
//! biriminde döner.

use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::dtype::Float;
use crate::error::{Result, TurkError};

/// Ölçekleme türü: `olcekle="standart"` ya da `olcekle="aralik"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OlcekTuru {
    /// Ortalama 0, standart sapma 1
    Standart,
    /// Eğitim verisindeki en küçük değer 0, en büyük değer 1
    Aralik,
}

/// Sütun başına `(x - kaydirma) / bolen`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Olcek {
    pub tur: OlcekTuru,
    pub kaydirma: Vec<Float>,
    pub bolen: Vec<Float>,
}

impl Olcek {
    fn uyum(&self, sutun: usize) -> Result<()> {
        if sutun == self.kaydirma.len() && sutun == self.bolen.len() {
            return Ok(());
        }
        Err(TurkError::ShapeMismatch(format!(
            "Veri {sutun} sütunlu, model {} sütunluk veriyle ölçeklenmiş",
            self.kaydirma.len()
        )))
    }

    /// Ham değerleri ölçekler.
    pub fn uygula(&self, x: &ArrayView2<Float>) -> Result<Array2<Float>> {
        self.uyum(x.ncols())?;
        Ok(Array2::from_shape_fn(x.dim(), |(i, j)| {
            (x[[i, j]] - self.kaydirma[j]) / self.bolen[j]
        }))
    }

    /// Ölçekli değerleri kendi birimine çevirir.
    pub fn geri_al(&self, x: &ArrayView2<Float>) -> Result<Array2<Float>> {
        self.uyum(x.ncols())?;
        Ok(Array2::from_shape_fn(x.dim(), |(i, j)| {
            x[[i, j]] * self.bolen[j] + self.kaydirma[j]
        }))
    }

    fn gecerli_mi(&self) -> bool {
        self.kaydirma.len() == self.bolen.len()
            && self.kaydirma.iter().all(|k| k.is_finite())
            && self.bolen.iter().all(|b| b.is_finite() && *b != 0.0)
    }
}

/// Modelle birlikte saklanan veri hazırlığı.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VeriHazirlik {
    /// Özellik sütunlarının ölçeği
    pub ozellik: Option<Olcek>,
    /// Hedefin ölçeği (sayı tahmininde)
    pub hedef: Option<Olcek>,
    /// Sınıf kimliği sırasıyla sınıf adları; etiketler sayıysa boş
    pub siniflar: Vec<String>,
}

impl VeriHazirlik {
    /// Dosyadan okunan kaydı denetler: bozuk bir ölçek sessizce NaN üretmesin.
    pub(crate) fn denetle(&self) -> Result<()> {
        if [&self.ozellik, &self.hedef]
            .into_iter()
            .flatten()
            .all(Olcek::gecerli_mi)
        {
            return Ok(());
        }
        Err(TurkError::deserialization_error(
            "Model dosyasındaki ölçek bilgisi bozuk",
        ))
    }
}

/// Sütun istatistikleri; değerler tek tek eklenir, `NaN` (boş hücre) sayılmaz.
#[derive(Debug, Clone)]
pub(crate) struct SutunOzeti {
    adet: usize,
    ortalama: f64,
    kareler: f64,
    en_az: f64,
    en_cok: f64,
}

impl SutunOzeti {
    pub(crate) fn yeni() -> Self {
        Self {
            adet: 0,
            ortalama: 0.0,
            kareler: 0.0,
            en_az: f64::INFINITY,
            en_cok: f64::NEG_INFINITY,
        }
    }

    pub(crate) fn ekle(&mut self, deger: Float) {
        let d = crate::dtype::to_f64(deger);
        if d.is_nan() {
            return;
        }
        self.adet += 1;
        let fark = d - self.ortalama;
        self.ortalama += fark / self.adet as f64;
        self.kareler += fark * (d - self.ortalama);
        self.en_az = self.en_az.min(d);
        self.en_cok = self.en_cok.max(d);
    }

    pub(crate) fn adet(&self) -> usize {
        self.adet
    }

    pub(crate) fn ortalama(&self) -> f64 {
        self.ortalama
    }
}

/// Sütun özetlerinden ölçek kurar. Hep aynı değeri taşıyan sütunda bölen 1'dir.
pub(crate) fn olcek_kur(tur: OlcekTuru, ozetler: &[SutunOzeti]) -> Olcek {
    let (kaydirma, bolen) = ozetler
        .iter()
        .map(|o| {
            let (k, b) = match tur {
                OlcekTuru::Standart => (o.ortalama, (o.kareler / o.adet.max(1) as f64).sqrt()),
                OlcekTuru::Aralik => (o.en_az, o.en_cok - o.en_az),
            };
            let bolen = crate::dtype::from_f64(b);
            // Yuvarlama artığı kadar sapma (ör. hep 0,1) gerçek bir yayılım değildir
            let sabit = !bolen.is_normal() || b <= k.abs() * 1e-12;
            (
                crate::dtype::from_f64(k),
                if sabit { 1.0 as Float } else { bolen },
            )
        })
        .unzip();
    Olcek {
        tur,
        kaydirma,
        bolen,
    }
}
