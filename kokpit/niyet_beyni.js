// ALPER niyet beyninin özellikleri ve eğitimi.
// Sayfa, arka plan işçisi (egitim_iscisi.js), hazır ağırlıkları üreten betik
// (_beyin_uret.mjs) ve testler aynı kodu kullanır.
import { INTENTS, DATASET, YABANCI } from "./alper_beyin.js";

export const AYAR = { epoch: 20, batch: 16, ogrenmeOrani: 0.003, sozluk: 1200, yumusatma: 0.1 };
/** Bu güvenin altındaki cümle «bilmiyorum» sayılır. */
export const GUVEN_ESIGI = 0.4;
/** Özellik ya da ayar kodu değişince artırın: eski ağırlıklar geçersiz olur. */
const SURUM = 1;

export function sadelestir(metin) {
  return String(metin || "").toLocaleLowerCase("tr-TR").normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "").replace(/ı/g, "i")
    .replace(/[^a-z0-9]+/g, " ").trim();
}

/**
 * Sözcükler ve sözcük içindeki 3-4 harflik parçalar. Harf parçaları Türkçe ekleri tolere eder:
 * «modelimi» ile «modeli» ortak parçalar taşır.
 */
export function parcala(metin) {
  const cikti = new Set();
  for (const sozcuk of sadelestir(metin).split(" ").filter(Boolean)) {
    cikti.add(`w:${sozcuk}`);
    const s = `<${sozcuk}>`;
    for (const n of [3, 4]) {
      if (s.length <= n) cikti.add(`c:${s}`);
      else for (let i = 0; i + n <= s.length; i++) cikti.add(`c:${s.slice(i, i + n)}`);
    }
  }
  return cikti;
}

export function sozlukKur(cumleler) {
  const df = new Map();
  for (const c of cumleler) for (const t of parcala(c)) df.set(t, (df.get(t) || 0) + 1);
  return [...df].filter(([, d]) => d > 1)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
    .slice(0, AYAR.sozluk)
    .map(([t, d]) => [t, Number((Math.log((1 + cumleler.length) / (1 + d)) + 1).toFixed(4))]);
}

/** Metni birim uzunlukta TF-IDF vektörüne çeviren işlev. */
export function vektorleyici(sozluk) {
  const yer = new Map(sozluk.map(([t, idf], i) => [t, [i, idf]]));
  return (metin) => {
    const v = new Array(sozluk.length).fill(0);
    for (const t of parcala(metin)) {
      const e = yer.get(t);
      if (e) v[e[0]] = e[1];
    }
    const boy = Math.hypot(...v) || 1;
    return v.map((x) => Number((x / boy).toFixed(5)));
  };
}

/** Niyet cümleleri + öğretilenler: [cümle, niyet indeksi]. */
export function ornekler(ogretilen = []) {
  const liste = INTENTS.flatMap((n, k) => (DATASET[n] || []).map((c) => [c, k]));
  for (const { phrase, intent } of ogretilen) {
    const k = INTENTS.indexOf(intent);
    // Tek öğretilen cümle 1400 örnek arasında kaybolmasın
    if (k >= 0) for (let i = 0; i < 4; i++) liste.push([phrase, k]);
  }
  return liste;
}

export function parmakIzi(ogretilen = []) {
  const metin = JSON.stringify([SURUM, AYAR, INTENTS, DATASET, YABANCI, ogretilen.map((o) => [o.phrase, o.intent])]);
  let h = 2166136261;
  for (let i = 0; i < metin.length; i++) h = Math.imul(h ^ metin.charCodeAt(i), 16777619);
  return (h >>> 0).toString(16);
}

/** Yalnız tahmin için gerekenler: optimizer durumu atılır, ağırlıklar 4 haneye yuvarlanır. */
export function modeliKucult(modelJson) {
  const m = JSON.parse(modelJson);
  m.optimizer_durumu = null;
  const yuvarla = (x) => (Array.isArray(x) ? x.map(yuvarla) : Number(x.toFixed(4)));
  for (const k of m.layers) {
    k.weights = yuvarla(k.weights);
    k.biases = yuvarla(k.biases);
  }
  return JSON.stringify(m);
}

/** `egitim` listesindeki örneklerle sıfırdan eğitir. Alan dışı cümlelere eşit dağılım öğretilir. */
export function agiEgit(AlperBeyin, egitim) {
  const sozluk = sozlukKur(egitim.map(([c]) => c));
  const vektor = vektorleyici(sozluk);
  const n = INTENTS.length, e = AYAR.yumusatma;
  const yabanci = YABANCI.map((c) => [c, -1]);
  const x = [], y = [];
  for (const [c, k] of [...egitim, ...yabanci]) {
    x.push(vektor(c));
    y.push(INTENTS.map((_, i) => (k < 0 ? 1 / n : (i === k ? 1 - e : 0) + e / n)));
  }
  const ag = new AlperBeyin(sozluk.length, n, AYAR.ogrenmeOrani);
  const sonuc = ag.egit(JSON.stringify(x), JSON.stringify(y), AYAR.epoch, AYAR.batch);
  return { ag, sozluk, vektor, metrikler: sonuc.metrics };
}

export function dogruluk(ag, vektor, liste) {
  let dogru = 0;
  for (const [c, k] of liste) dogru += JSON.parse(ag.niyet_tahmin(JSON.stringify(vektor(c)))).intent_index === k;
  return dogru / liste.length;
}

/** Eğitir ve saklanabilir (JSON) beyin döndürür. */
export function beyinEgit(AlperBeyin, ogretilen = []) {
  const liste = ornekler(ogretilen);
  const { ag, sozluk, vektor, metrikler } = agiEgit(AlperBeyin, liste);
  const beyin = {
    hash: parmakIzi(ogretilen),
    sample_count: liste.length,
    final_accuracy: dogruluk(ag, vektor, liste),
    metrics: metrikler,
    sozluk,
    model_json: modeliKucult(ag.model_json()),
  };
  ag.free();
  return beyin;
}
