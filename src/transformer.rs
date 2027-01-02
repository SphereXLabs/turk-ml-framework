//! Katman normalizasyonu ve Transformer bloğu.
//!
//! Blok, normalizasyonu önde uygulayan (pre-norm) düzendedir:
//!
//! ```text
//! h = x + dikkat(norm₁(x)) · Wo + bo
//! y = h + gelu(norm₂(h) · W₁ + b₁) · W₂ + b₂
//! ```
//!
//! `x + …` toplamları artık bağlantılardır: gradyan her bloktan değişmeden de geçer, bu
//! yüzden bloklar üst üste konabilir. Girdi düzeni `dikkat` ile aynıdır:
//! `(batch, sekans * boyut)`.
//!
//! Bloğun bütün ağırlıkları tek satırlık bir matriste, bütün bias'ları (norm kaydırmaları
//! dahil) başka bir satırda sunulur; optimizer'lar ve model dosyası öteki katmanlardaki
//! yolu kullanır.

use crate::aktivasyon::Activation;
use crate::dikkat::{konum_kodlamasi, OzDikkat};
use crate::dtype::Float;
use crate::error::{Result, TurkError};
use crate::hesap::carp;
use crate::initializers::{GlorotUniform, Initializer};
use crate::layer::Layer;
use ndarray::{s, Array2, ArrayView2, Axis};
use std::collections::HashMap;

const EPSILON: Float = 1e-5;

/// Satır normalizasyonunun geri yayılımda gereken ara değerleri.
#[derive(Debug, Clone)]
struct NormOnbellek {
    x_norm: Array2<Float>,
    /// `(satır, 1)`
    std: Array2<Float>,
}

/// Her satırı kendi ortalaması ve sapmasıyla normalize eder: `γ ⊙ (x − μ)/σ + β`.
fn norm_ileri(
    x: &ArrayView2<Float>,
    gama: &Array2<Float>,
    beta: &Array2<Float>,
) -> (Array2<Float>, NormOnbellek) {
    let n = x.ncols() as Float;
    let ortalama = x.sum_axis(Axis(1)).insert_axis(Axis(1)) / n;
    let fark = x - &ortalama;
    let varyans = (&fark * &fark).sum_axis(Axis(1)).insert_axis(Axis(1)) / n;
    let std = varyans.mapv(|v| (v + EPSILON).sqrt());
    let x_norm = fark / &std;
    (&x_norm * gama + beta, NormOnbellek { x_norm, std })
}

/// [`norm_ileri`]'nin geri yayılımı: (dx, dγ, dβ).
fn norm_geri(
    dy: &ArrayView2<Float>,
    ob: &NormOnbellek,
    gama: &Array2<Float>,
) -> (Array2<Float>, Array2<Float>, Array2<Float>) {
    let d_gama = (dy * &ob.x_norm).sum_axis(Axis(0)).insert_axis(Axis(0));
    let d_beta = dy.sum_axis(Axis(0)).insert_axis(Axis(0));
    let g = dy * gama;
    let n = g.ncols() as Float;
    let ortalama = g.sum_axis(Axis(1)).insert_axis(Axis(1)) / n;
    let izdusum = (&g * &ob.x_norm).sum_axis(Axis(1)).insert_axis(Axis(1)) / n;
    let dx = (g - &ortalama - &ob.x_norm * &izdusum) / &ob.std;
    (dx, d_gama, d_beta)
}

fn sekil_hatasi(ad: &str) -> impl Fn(ndarray::ShapeError) -> TurkError + '_ {
    move |e| TurkError::ShapeMismatch(format!("{ad}: {e}"))
}

// ─── Katman normalizasyonu ──────────────────────────────────────────────────

/// Katman normalizasyonu. `sekans > 1` ise her zaman adımı ayrı normalize edilir.
/// BatchNorm'dan farkı: batch'teki öteki örneklere bakmaz, eğitimde ve çıkarımda aynıdır.
#[derive(Debug, Clone)]
pub struct KatmanNorm {
    pub boyut: usize,
    pub sekans: usize,
    /// `(1, boyut)`, başlangıçta 1
    pub gama: Array2<Float>,
    /// `(1, boyut)`, başlangıçta 0
    pub beta: Array2<Float>,
    pub trainable: bool,
    onbellek: Option<NormOnbellek>,
}

impl KatmanNorm {
    pub fn new(boyut: usize, sekans: usize) -> Result<Self> {
        if boyut < 2 || sekans == 0 {
            return Err(TurkError::LayerError(
                "katman_norm: boyut en az 2, sekans en az 1 olmalı".into(),
            ));
        }
        Ok(Self {
            boyut,
            sekans,
            gama: Array2::ones((1, boyut)),
            beta: Array2::zeros((1, boyut)),
            trainable: true,
            onbellek: None,
        })
    }

    fn adimlar(&self, m: &ArrayView2<Float>) -> Result<Array2<Float>> {
        let beklenen = self.sekans * self.boyut;
        if m.ncols() != beklenen {
            return Err(TurkError::ShapeMismatch(format!(
                "katman_norm: beklenen {beklenen} özellik (sekans {} × boyut {}), gelen {}",
                self.sekans,
                self.boyut,
                m.ncols()
            )));
        }
        Array2::from_shape_vec(
            (m.nrows() * self.sekans, self.boyut),
            m.iter().copied().collect(),
        )
        .map_err(sekil_hatasi("katman_norm"))
    }
}

impl Layer for KatmanNorm {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        let x = self.adimlar(input)?;
        let (y, ob) = norm_ileri(&x.view(), &self.gama, &self.beta);
        self.onbellek = Some(ob);
        y.into_shape(input.dim())
            .map_err(sekil_hatasi("katman_norm"))
    }

    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let ob = self.onbellek.as_ref().ok_or_else(|| {
            TurkError::LayerError("katman_norm: forward çağrılmadan backward yapılamaz".into())
        })?;
        let dy = self.adimlar(grad_output)?;
        let (dx, dg, db) = norm_geri(&dy.view(), ob, &self.gama);
        let dx = dx
            .into_shape(input.dim())
            .map_err(sekil_hatasi("katman_norm"))?;
        Ok((dx, dg, db))
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if self.trainable {
            self.gama.scaled_add(-learning_rate, grad_weights);
            self.beta.scaled_add(-learning_rate, grad_biases);
        }
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.gama.clone())
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(self.beta.clone())
    }
    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        ayni_boyut("katman_norm", w, &self.gama)?;
        self.gama = w.to_owned();
        Ok(())
    }
    fn set_biases(&mut self, b: &ArrayView2<Float>) -> Result<()> {
        ayni_boyut("katman_norm", b, &self.beta)?;
        self.beta = b.to_owned();
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "LayerNorm"
    }
    fn input_size(&self) -> usize {
        self.sekans * self.boyut
    }
    fn output_size(&self) -> usize {
        self.sekans * self.boyut
    }
    fn param_count(&self) -> usize {
        2 * self.boyut
    }
    fn set_trainable(&mut self, t: bool) {
        self.trainable = t;
    }
    fn is_trainable(&self) -> bool {
        self.trainable
    }
    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }
    fn reset(&mut self) {
        self.onbellek = None;
    }
    fn weights_as_vec(&self) -> Vec<Float> {
        self.gama.iter().copied().collect()
    }
    fn biases_as_vec(&self) -> Vec<Float> {
        self.beta.iter().copied().collect()
    }
    fn dropout_rate(&self) -> Option<Float> {
        None
    }
    fn use_batch_norm(&self) -> Option<bool> {
        None
    }
    fn layer_metadata(&self) -> HashMap<String, Float> {
        HashMap::from([
            ("boyut".into(), self.boyut as Float),
            ("sekans".into(), self.sekans as Float),
        ])
    }
}

fn ayni_boyut(ad: &str, gelen: &ArrayView2<Float>, mevcut: &Array2<Float>) -> Result<()> {
    if gelen.dim() == mevcut.dim() {
        return Ok(());
    }
    Err(TurkError::ShapeMismatch(format!(
        "{ad}: {:?} boyutlu ağırlık bekleniyordu, {:?} geldi",
        mevcut.dim(),
        gelen.dim()
    )))
}

// ─── Transformer bloğu ──────────────────────────────────────────────────────

/// Bloğun çıktısı.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlokCikisi {
    /// Zaman adımlarının ortalaması, `(batch, boyut)`
    Ortalama,
    /// Son gerçek adım, `(batch, boyut)`; metin üretiminde
    Son,
    /// Bütün adımlar, `(batch, sekans * boyut)`; üst üste bloklar için
    Dizi,
}

#[derive(Debug, Clone)]
struct BlokOnbellek {
    gecerli: Vec<Vec<bool>>,
    norm1: NormOnbellek,
    /// Dikkatin girdisi, `(batch, sekans * boyut)`
    n1: Array2<Float>,
    /// Dikkatin çıktısı, `(batch * sekans, boyut)`
    dikkat: Array2<Float>,
    norm2: NormOnbellek,
    n2: Array2<Float>,
    /// Aktivasyondan önce ve sonra
    z: Array2<Float>,
    r: Array2<Float>,
}

/// Transformer kodlayıcı bloğu: çok başlıklı öz-dikkat + ileri beslemeli ağ.
#[derive(Debug, Clone)]
pub struct TransformerBlok {
    pub boyut: usize,
    pub sekans: usize,
    /// İleri beslemeli ağın gizli boyutu (varsayılan `4 * boyut`)
    pub gizli: usize,
    pub cikis: BlokCikisi,
    /// Girdiye sinüs/kosinüs konum kodlaması eklenir mi
    pub konum: bool,
    pub trainable: bool,
    dikkat: OzDikkat,
    gama1: Array2<Float>,
    beta1: Array2<Float>,
    wo: Array2<Float>,
    bo: Array2<Float>,
    gama2: Array2<Float>,
    beta2: Array2<Float>,
    w1: Array2<Float>,
    b1: Array2<Float>,
    w2: Array2<Float>,
    b2: Array2<Float>,
    onbellek: Option<BlokOnbellek>,
}

impl TransformerBlok {
    pub fn new(
        boyut: usize,
        sekans: usize,
        baslik: usize,
        gizli: usize,
        cikis: BlokCikisi,
    ) -> Result<Self> {
        if boyut < 2 || sekans == 0 || gizli == 0 {
            return Err(TurkError::LayerError(
                "transformer: boyut en az 2, sekans ve gizli en az 1 olmalı".into(),
            ));
        }
        if baslik == 0 || !boyut.is_multiple_of(baslik) {
            return Err(TurkError::LayerError(format!(
                "transformer: boyut ({boyut}) başlık sayısına ({baslik}) tam bölünmeli"
            )));
        }
        let mut dikkat = OzDikkat::new(boyut, boyut, sekans, true)?.baslik_ile(baslik)?;
        // Konum kodlaması artık bağlantıya da girsin diye blokta eklenir
        dikkat.konum = false;
        let kur = |sekil| GlorotUniform::new().initialize(sekil);
        Ok(Self {
            boyut,
            sekans,
            gizli,
            cikis,
            konum: true,
            trainable: true,
            dikkat,
            gama1: Array2::ones((1, boyut)),
            beta1: Array2::zeros((1, boyut)),
            wo: kur((boyut, boyut))?,
            bo: Array2::zeros((1, boyut)),
            gama2: Array2::ones((1, boyut)),
            beta2: Array2::zeros((1, boyut)),
            w1: kur((boyut, gizli))?,
            b1: Array2::zeros((1, gizli)),
            w2: kur((gizli, boyut))?,
            b2: Array2::zeros((1, boyut)),
            onbellek: None,
        })
    }

    /// Tamamen sıfır girdi adımlarını dolgu sayar (`gommeli(dolgu=evet)` üretir).
    pub fn maske_ile(mut self, maske: bool) -> Self {
        self.dikkat.maske = maske;
        self
    }

    pub fn maske(&self) -> bool {
        self.dikkat.maske
    }

    pub fn baslik(&self) -> usize {
        self.dikkat.baslik
    }

    fn agirliklar(&self) -> [&Array2<Float>; 6] {
        [
            &self.gama1,
            &self.dikkat.weights,
            &self.wo,
            &self.gama2,
            &self.w1,
            &self.w2,
        ]
    }

    fn agirliklar_mut(&mut self) -> [&mut Array2<Float>; 6] {
        [
            &mut self.gama1,
            &mut self.dikkat.weights,
            &mut self.wo,
            &mut self.gama2,
            &mut self.w1,
            &mut self.w2,
        ]
    }

    fn biaslar(&self) -> [&Array2<Float>; 6] {
        [
            &self.beta1,
            &self.dikkat.biases,
            &self.bo,
            &self.beta2,
            &self.b1,
            &self.b2,
        ]
    }

    fn biaslar_mut(&mut self) -> [&mut Array2<Float>; 6] {
        [
            &mut self.beta1,
            &mut self.dikkat.biases,
            &mut self.bo,
            &mut self.beta2,
            &mut self.b1,
            &mut self.b2,
        ]
    }

    /// Dolgu adımlarının satırlarını sıfırlar.
    fn dolguyu_sifirla(&self, m: &mut Array2<Float>, gecerli: &[Vec<bool>]) {
        if !self.dikkat.maske {
            return;
        }
        for (mut satir, &g) in m.rows_mut().into_iter().zip(gecerli.iter().flatten()) {
            if !g {
                satir.fill(0.0);
            }
        }
    }

    fn duz(&self, m: Array2<Float>) -> Result<Array2<Float>> {
        let batch = m.nrows() / self.sekans;
        m.into_shape((batch, self.sekans * self.boyut))
            .map_err(sekil_hatasi("transformer"))
    }

    fn adimlar(&self, m: Array2<Float>) -> Result<Array2<Float>> {
        let n = m.nrows() * self.sekans;
        m.into_shape((n, self.boyut))
            .map_err(sekil_hatasi("transformer"))
    }
}

/// Parçaları tek satırlık matriste birleştirir.
fn paketle(parcalar: &[&Array2<Float>]) -> Array2<Float> {
    let v: Vec<Float> = parcalar.iter().flat_map(|p| p.iter().copied()).collect();
    Array2::from_shape_fn((1, v.len()), |(_, j)| v[j])
}

/// [`paketle`]'nin tersi.
fn ac(m: &ArrayView2<Float>, parcalar: &mut [&mut Array2<Float>]) -> Result<()> {
    let toplam: usize = parcalar.iter().map(|p| p.len()).sum();
    if m.dim() != (1, toplam) {
        return Err(TurkError::ShapeMismatch(format!(
            "transformer: (1, {toplam}) boyutlu ağırlık bekleniyordu, {:?} geldi",
            m.dim()
        )));
    }
    let mut degerler = m.iter().copied();
    for p in parcalar {
        for (hedef, d) in p.iter_mut().zip(degerler.by_ref()) {
            *hedef = d;
        }
    }
    Ok(())
}

impl Layer for TransformerBlok {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        let (t, d) = (self.sekans, self.boyut);
        if input.ncols() != t * d {
            return Err(TurkError::ShapeMismatch(format!(
                "transformer: beklenen {} özellik (sekans {t} × boyut {d}), gelen {}",
                t * d,
                input.ncols()
            )));
        }
        let batch = input.nrows();
        let mut x = Array2::from_shape_vec((batch * t, d), input.iter().copied().collect())
            .map_err(sekil_hatasi("transformer"))?;
        let gecerli: Vec<Vec<bool>> = (0..batch)
            .map(|b| {
                let adimlar: Vec<bool> = (0..t)
                    .map(|ti| !self.dikkat.maske || x.row(b * t + ti).iter().any(|&v| v != 0.0))
                    .collect();
                // Bütünü dolgu olan örnekte maske uygulanmaz (`dikkat` ile aynı)
                if adimlar.contains(&true) {
                    adimlar
                } else {
                    vec![true; t]
                }
            })
            .collect();
        if self.konum {
            let pe = konum_kodlamasi(t, d);
            for b in 0..batch {
                let mut blok = x.slice_mut(s![b * t..(b + 1) * t, ..]);
                blok += &pe;
            }
        }

        let (mut n1, norm1) = norm_ileri(&x.view(), &self.gama1, &self.beta1);
        self.dolguyu_sifirla(&mut n1, &gecerli);
        let n1 = self.duz(n1)?;
        let dikkat = self.dikkat.ileri(&n1.view(), Some(&gecerli))?;
        let dikkat = self.adimlar(dikkat)?;
        let h = x + carp(&dikkat.view(), &self.wo.view())? + &self.bo;

        let (n2, norm2) = norm_ileri(&h.view(), &self.gama2, &self.beta2);
        let z = carp(&n2.view(), &self.w1.view())? + &self.b1;
        let r = Activation::Gelu.forward(&z);
        let mut y = h + carp(&r.view(), &self.w2.view())? + &self.b2;
        self.dolguyu_sifirla(&mut y, &gecerli);

        let cikti = match self.cikis {
            BlokCikisi::Dizi => self.duz(y)?,
            havuz => {
                let mut c = Array2::zeros((batch, d));
                for (b, g) in gecerli.iter().enumerate() {
                    for (ti, pay) in havuz_paylari(havuz, g) {
                        c.row_mut(b).scaled_add(pay, &y.row(b * t + ti));
                    }
                }
                c
            }
        };
        self.onbellek = Some(BlokOnbellek {
            gecerli,
            norm1,
            n1,
            dikkat,
            norm2,
            n2,
            z,
            r,
        });
        Ok(cikti)
    }

    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let ob = self.onbellek.as_ref().ok_or_else(|| {
            TurkError::LayerError("transformer: forward çağrılmadan backward yapılamaz".into())
        })?;
        let (batch, t, d) = (input.nrows(), self.sekans, self.boyut);
        if grad_output.dim() != (batch, self.output_size()) {
            return Err(TurkError::ShapeMismatch(format!(
                "transformer backward: beklenen {:?} gradyan, gelen {:?}",
                (batch, self.output_size()),
                grad_output.dim()
            )));
        }
        let mut dy = match self.cikis {
            BlokCikisi::Dizi => {
                Array2::from_shape_vec((batch * t, d), grad_output.iter().copied().collect())
                    .map_err(sekil_hatasi("transformer"))?
            }
            havuz => {
                let mut dy = Array2::zeros((batch * t, d));
                for (b, g) in ob.gecerli.iter().enumerate() {
                    for (ti, pay) in havuz_paylari(havuz, g) {
                        dy.row_mut(b * t + ti).scaled_add(pay, &grad_output.row(b));
                    }
                }
                dy
            }
        };
        self.dolguyu_sifirla(&mut dy, &ob.gecerli);
        let topla = |m: &Array2<Float>| m.sum_axis(Axis(0)).insert_axis(Axis(0));

        // İleri beslemeli dal
        let d_w2 = carp(&ob.r.t(), &dy.view())?;
        let d_b2 = topla(&dy);
        let dr = carp(&dy.view(), &self.w2.t())?;
        let dz = Activation::Gelu.geri_yay(&ob.z, &dr.view());
        let d_w1 = carp(&ob.n2.t(), &dz.view())?;
        let d_b1 = topla(&dz);
        let dn2 = carp(&dz.view(), &self.w1.t())?;
        let (dh, d_gama2, d_beta2) = norm_geri(&dn2.view(), &ob.norm2, &self.gama2);
        let dh = dh + &dy;

        // Dikkat dalı
        let d_wo = carp(&ob.dikkat.t(), &dh.view())?;
        let d_bo = topla(&dh);
        let da = self.duz(carp(&dh.view(), &self.wo.t())?)?;
        let (dn1, d_wd, d_bd) = self.dikkat.backward(&ob.n1.view(), &da.view())?;
        let mut dn1 = self.adimlar(dn1)?;
        self.dolguyu_sifirla(&mut dn1, &ob.gecerli);
        let (dx, d_gama1, d_beta1) = norm_geri(&dn1.view(), &ob.norm1, &self.gama1);

        Ok((
            self.duz(dx + &dh)?,
            paketle(&[&d_gama1, &d_wd, &d_wo, &d_gama2, &d_w1, &d_w2]),
            paketle(&[&d_beta1, &d_bd, &d_bo, &d_beta2, &d_b1, &d_b2]),
        ))
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if self.trainable {
            let w = self.get_weights()? - &(grad_weights * learning_rate);
            let b = self.get_biases()? - &(grad_biases * learning_rate);
            self.set_weights(&w.view())?;
            self.set_biases(&b.view())?;
        }
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(paketle(&self.agirliklar()))
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(paketle(&self.biaslar()))
    }
    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        ac(w, &mut self.agirliklar_mut())
    }
    fn set_biases(&mut self, b: &ArrayView2<Float>) -> Result<()> {
        ac(b, &mut self.biaslar_mut())
    }
    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "TransformerBlock"
    }
    fn input_size(&self) -> usize {
        self.sekans * self.boyut
    }
    fn output_size(&self) -> usize {
        match self.cikis {
            BlokCikisi::Dizi => self.sekans * self.boyut,
            _ => self.boyut,
        }
    }
    fn param_count(&self) -> usize {
        self.agirliklar()
            .iter()
            .chain(&self.biaslar())
            .map(|p| p.len())
            .sum()
    }
    fn set_trainable(&mut self, t: bool) {
        self.trainable = t;
    }
    fn is_trainable(&self) -> bool {
        self.trainable
    }
    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }
    fn reset(&mut self) {
        self.onbellek = None;
        self.dikkat.reset();
    }
    fn weights_as_vec(&self) -> Vec<Float> {
        paketle(&self.agirliklar()).into_raw_vec()
    }
    fn biases_as_vec(&self) -> Vec<Float> {
        paketle(&self.biaslar()).into_raw_vec()
    }
    fn dropout_rate(&self) -> Option<Float> {
        None
    }
    fn use_batch_norm(&self) -> Option<bool> {
        None
    }
    fn layer_metadata(&self) -> HashMap<String, Float> {
        let evet = |b: bool| if b { 1.0 } else { 0.0 };
        HashMap::from([
            ("boyut".into(), self.boyut as Float),
            ("sekans".into(), self.sekans as Float),
            ("baslik".into(), self.dikkat.baslik as Float),
            ("gizli".into(), self.gizli as Float),
            ("maske".into(), evet(self.dikkat.maske)),
            ("konum".into(), evet(self.konum)),
            (
                "cikis".into(),
                match self.cikis {
                    BlokCikisi::Ortalama => 0.0,
                    BlokCikisi::Son => 1.0,
                    BlokCikisi::Dizi => 2.0,
                },
            ),
        ])
    }
}

/// Havuzlamada her gerçek adımın payı.
fn havuz_paylari(havuz: BlokCikisi, gecerli: &[bool]) -> Vec<(usize, Float)> {
    let mut adimlar = gecerli
        .iter()
        .enumerate()
        .filter(|(_, &g)| g)
        .map(|(i, _)| i);
    match havuz {
        BlokCikisi::Son => adimlar.next_back().map(|i| (i, 1.0)).into_iter().collect(),
        _ => {
            let pay = 1.0 / gecerli.iter().filter(|&&g| g).count() as Float;
            adimlar.map(|i| (i, pay)).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn rastgele(satir: usize, sutun: usize, tohum: u64) -> Array2<Float> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(tohum);
        Array2::from_shape_fn((satir, sutun), |_| rng.gen_range(-1.0..1.0))
    }

    /// Her ağırlığın, bias'ın ve verilen girdilerin gradyanını sayısal türevle karşılaştırır.
    #[cfg(not(feature = "f32"))]
    fn gradyan_kontrolu(katman: &mut dyn Layer, x: &Array2<Float>, girdiler: &[(usize, usize)]) {
        let w = katman.get_weights().unwrap();
        let b = katman.get_biases().unwrap();
        let w = &w + &(rastgele(w.nrows(), w.ncols(), 11) * 0.1);
        let b = &b + &(rastgele(b.nrows(), b.ncols(), 12) * 0.1);
        katman.set_weights(&w.view()).unwrap();
        katman.set_biases(&b.view()).unwrap();
        let r = rastgele(x.nrows(), katman.output_size(), 13);
        katman.forward(&x.view()).unwrap();
        let (gx, gw, gb) = katman.backward(&x.view(), &r.view()).unwrap();
        let eps = 1e-5;
        let mut olc = |w: &Array2<Float>, b: &Array2<Float>, x: &Array2<Float>| {
            katman.set_weights(&w.view()).unwrap();
            katman.set_biases(&b.view()).unwrap();
            (katman.forward(&x.view()).unwrap() * &r).sum()
        };
        let kontrol = |analitik: Float, arti: Float, eksi: Float, ne: String| {
            let sayisal = (arti - eksi) / (2.0 * eps);
            let olcek = analitik.abs().max(sayisal.abs()).max(1.0);
            assert!(
                (analitik - sayisal).abs() / olcek < 1e-6,
                "{ne}: analitik {analitik} ≠ sayısal {sayisal}"
            );
        };
        for j in 0..w.ncols() {
            let (mut a, mut e) = (w.clone(), w.clone());
            a[[0, j]] += eps;
            e[[0, j]] -= eps;
            kontrol(
                gw[[0, j]],
                olc(&a, &b, x),
                olc(&e, &b, x),
                format!("dW[{j}]"),
            );
        }
        for j in 0..b.ncols() {
            let (mut a, mut e) = (b.clone(), b.clone());
            a[[0, j]] += eps;
            e[[0, j]] -= eps;
            kontrol(
                gb[[0, j]],
                olc(&w, &a, x),
                olc(&w, &e, x),
                format!("db[{j}]"),
            );
        }
        for &idx in girdiler {
            let (mut a, mut e) = (x.clone(), x.clone());
            a[idx] += eps;
            e[idx] -= eps;
            kontrol(
                gx[idx],
                olc(&w, &b, &a),
                olc(&w, &b, &e),
                format!("dx{idx:?}"),
            );
        }
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn katman_norm_gradyani() {
        let hepsi: Vec<_> = (0..2).flat_map(|i| (0..12).map(move |j| (i, j))).collect();
        gradyan_kontrolu(
            &mut KatmanNorm::new(4, 3).unwrap(),
            &rastgele(2, 12, 1),
            &hepsi,
        );
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn blok_gradyani() {
        let (d, t) = (4, 5);
        for cikis in [BlokCikisi::Ortalama, BlokCikisi::Son, BlokCikisi::Dizi] {
            for maske in [false, true] {
                let mut blok = TransformerBlok::new(d, t, 2, 6, cikis)
                    .unwrap()
                    .maske_ile(maske);
                blok.konum = maske;
                let mut x = rastgele(2, t * d, 3);
                let mut girdiler: Vec<_> = (0..t * d).map(|j| (1, j)).collect();
                if maske {
                    // 0. örnekte ilk iki, 1. örnekte ilk adım dolgu; dolgudaki küçük bir
                    // değişiklik maskeyi değiştirir, orada sayısal türev alınmaz
                    x.slice_mut(s![0, ..2 * d]).fill(0.0);
                    x.slice_mut(s![1, ..d]).fill(0.0);
                    girdiler.retain(|&(_, j)| j >= d);
                }
                gradyan_kontrolu(&mut blok, &x, &girdiler);
            }
        }
    }

    #[test]
    fn norm_her_adimi_ayri_normalize_eder() {
        let mut k = KatmanNorm::new(4, 2).unwrap();
        let x = rastgele(3, 8, 5) * 50.0 + 7.0;
        let y = k.forward(&x.view()).unwrap();
        for satir in y.rows() {
            for adim in [satir.slice(s![..4]), satir.slice(s![4..])] {
                assert!(adim.sum().abs() < 1e-3);
                assert!((adim.mapv(|v| v * v).sum() / 4.0 - 1.0).abs() < 1e-3);
            }
        }
        assert!(k.forward(&rastgele(1, 7, 1).view()).is_err());
        assert!(KatmanNorm::new(1, 2).is_err());
    }

    /// Solda ne kadar dolgu olursa olsun gerçek adımların sonucu değişmez ve dolgu
    /// adımları üstteki blok için sıfır kalır.
    #[test]
    fn dolgu_sonucu_degistirmez() {
        let d = 4;
        let mut kisa = TransformerBlok::new(d, 3, 2, 8, BlokCikisi::Ortalama)
            .unwrap()
            .maske_ile(true);
        kisa.konum = false;
        let x = rastgele(1, 3 * d, 7);
        let beklenen = kisa.forward(&x.view()).unwrap();
        for cikis in [BlokCikisi::Ortalama, BlokCikisi::Dizi] {
            let mut uzun = TransformerBlok::new(d, 5, 2, 8, cikis)
                .unwrap()
                .maske_ile(true);
            uzun.konum = false;
            uzun.set_weights(&kisa.get_weights().unwrap().view())
                .unwrap();
            uzun.set_biases(&kisa.get_biases().unwrap().view()).unwrap();
            let mut dolgulu = Array2::zeros((1, 5 * d));
            dolgulu.slice_mut(s![.., 2 * d..]).assign(&x);
            let y = uzun.forward(&dolgulu.view()).unwrap();
            if cikis == BlokCikisi::Dizi {
                assert!(y.slice(s![.., ..2 * d]).iter().all(|&v| v == 0.0));
                assert!(y.slice(s![.., 2 * d..]).iter().all(|&v| v != 0.0));
            } else {
                for (a, b) in y.iter().zip(&beklenen) {
                    assert!((a - b).abs() < 1e-5, "{a} ≠ {b}");
                }
            }
        }
    }

    /// Özellikleri eşit bir adım normdan sonra sıfır vektör olur ama dolgu değildir.
    #[test]
    fn normda_sifirlanan_adim_dolgu_sayilmaz() {
        let mut maskesiz = TransformerBlok::new(2, 2, 1, 4, BlokCikisi::Dizi).unwrap();
        maskesiz.konum = false;
        let mut maskeli = maskesiz.clone().maske_ile(true);
        let x = ndarray::array![[1.0, 1.0, 1.0, 3.0]];
        assert_eq!(
            maskesiz.forward(&x.view()).unwrap(),
            maskeli.forward(&x.view()).unwrap()
        );
        let g = Array2::ones((1, 4));
        assert_eq!(
            maskesiz.backward(&x.view(), &g.view()).unwrap(),
            maskeli.backward(&x.view(), &g.view()).unwrap()
        );
    }

    /// Ortadaki belirtecin sınıfı, dizinin başındaki belirtece bağlıdır: yalnız dikkatle
    /// öğrenilebilir. Üst üste bloklar öğrenir, kaydedilip yüklenince aynı sonucu verir.
    #[test]
    fn yigin_ogrenir_ve_kaydedilir() {
        use crate::katman_kayit::KatmanKayit;
        use crate::model::Sequential;
        crate::rastgele::tohum_ayarla(Some(5));
        let kayit = KatmanKayit::varsayilan();
        let mut model = Sequential::new();
        for k in [
            "gommeli(kelime=6, boyut=8, sekans=6)",
            "transformer(boyut=8, sekans=6, baslik=2, dizi_dondur=evet)",
            "transformer(boyut=8, sekans=6, baslik=2, gizli=16, konum=hayir, havuz=\"son\")",
            "katman_norm(8)",
            "yogun(8, 1, \"sigmoid\")",
        ] {
            model.add_boxed(kayit.dsl_olustur_tamam(k).unwrap());
        }
        model.compile_with_loss(
            Box::new(crate::optimizer::Adam::new(0.005, 0.9, 0.999, 1e-8)),
            Box::new(crate::loss::BinaryCrossentropy),
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let x = Array2::from_shape_fn((96, 6), |_| rng.gen_range(0..6) as Float);
        let y = Array2::from_shape_fn((96, 1), |(i, _)| {
            Float::from(u8::from(x[[i, 0]] as usize & 1 == 0))
        });
        model.fit(&x.view(), &y.view(), 60, 16, None).unwrap();
        let p = model.predict(&x.view()).unwrap();
        let dogru = p
            .iter()
            .zip(&y)
            .filter(|(p, y)| (**p >= 0.5) == (**y >= 0.5))
            .count();
        assert!(dogru >= 92, "{dogru}/96");

        let mut json = Sequential::new();
        json.load_from_json_str(&model.to_json_string().unwrap())
            .unwrap();
        let mut ikili = Sequential::new();
        ikili
            .load_from_ikili_bytes(&model.to_ikili_bytes().unwrap())
            .unwrap();
        for m in [&mut json, &mut ikili] {
            for (a, b) in m.predict(&x.view()).unwrap().iter().zip(&p) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }
}
