// Sayfayla sunulan hazır ALPER beyninin (kokpit/beyin.json) testleri. WASM gerekmez:
// aynı ağırlıklarla ileri geçiş burada düz JavaScript ile yapılır.
// Çalıştırma: node --test kokpit/testler/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DATASET, INTENTS, YABANCI } from "../alper_beyin.js";
import { GUVEN_ESIGI, ornekler, parcala, parmakIzi, sadelestir, vektorleyici } from "../niyet_beyni.js";

const oku = (yol) => JSON.parse(readFileSync(new URL(yol, import.meta.url), "utf8"));
const beyin = oku("../beyin.json");
// Eğitimde bulunmayan, elle yazılmış cümleler. `_yabanci`: hiçbir niyete uymayanlar.
const { _yabanci: yabanci, ...sinama } = oku("./niyet_sinama.json");
const vektor = vektorleyici(beyin.sozluk);
const katmanlar = JSON.parse(beyin.model_json).layers;

function tahmin(cumle) {
  let v = vektor(cumle);
  for (const k of katmanlar) {
    const z = Array.from({ length: k.output_size }, (_, j) =>
      v.reduce((t, x, i) => (x ? t + x * k.weights[i * k.output_size + j] : t), k.biases[j]));
    if (k.activation === "Softmax") {
      const m = Math.max(...z), e = z.map((a) => Math.exp(a - m)), t = e.reduce((a, b) => a + b);
      v = e.map((a) => a / t);
    } else v = z.map((a) => Math.max(0, a));
  }
  const guven = Math.max(...v);
  return { niyet: INTENTS[v.indexOf(guven)], guven };
}

test("beyin.json güncel cümlelerle üretilmiş", () => {
  assert.equal(beyin.hash, parmakIzi(), "yeniden üretin: node kokpit/_beyin_uret.mjs");
  assert.equal(beyin.sample_count, ornekler().length);
});

test("eğitim cümleleri doğru sınıflanır", () => {
  const liste = INTENTS.flatMap((n) => DATASET[n].map((c) => [c, n]));
  const dogru = liste.filter(([c, n]) => tahmin(c).niyet === n).length;
  assert.ok(dogru / liste.length > 0.95, `${dogru}/${liste.length}`);
});

test("görülmemiş cümlelerde niyet doğruluğu", () => {
  const liste = Object.entries(sinama).flatMap(([n, cumleler]) => cumleler.map((c) => [c, n]));
  const yanlis = liste.filter(([c, n]) => tahmin(c).niyet !== n);
  assert.ok(yanlis.length / liste.length < 0.25, yanlis.map(([c, n]) => `${c} (${n}) → ${tahmin(c).niyet}`).join("\n"));
});

test("alan dışı cümlelerin çoğunda beyin emin değildir", () => {
  const emin = yabanci.filter((c) => tahmin(c).guven >= GUVEN_ESIGI);
  assert.ok(emin.length / yabanci.length <= 0.25, emin.map((c) => `${c} → ${tahmin(c).niyet}`).join("\n"));
});

test("sınama cümleleri eğitimde yok", () => {
  const egitim = new Set([...Object.values(DATASET).flat(), ...YABANCI].map(sadelestir));
  const ortak = [...Object.values(sinama).flat(), ...yabanci].filter((c) => egitim.has(sadelestir(c)));
  assert.deepEqual(ortak, []);
});

test("özellikler Türkçe harf ve ek farkına dayanıklı", () => {
  assert.equal(sadelestir("IŞIK Çok İyi!"), "isik cok iyi");
  assert.deepEqual(parcala("ÖĞREN"), parcala("ogren"));
  const ortak = [...parcala("modelimi")].filter((p) => parcala("modeli").has(p));
  assert.ok(ortak.length >= 5);
});

test("öğretilen cümle parmak izini değiştirir", () => {
  assert.notEqual(parmakIzi([{ phrase: "yeni cümle", intent: "selamlama" }]), parmakIzi());
});
