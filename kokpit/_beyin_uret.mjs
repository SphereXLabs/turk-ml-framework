// Sayfayla sunulan hazır ALPER ağırlıklarını (kokpit/beyin.json) üretir.
// alper_beyin.js'teki cümleler ya da niyet_beyni.js değişince yeniden çalıştırın:
//
//   wasm-pack build --target web --out-dir playground/pkg --no-default-features --features wasm
//   node kokpit/_beyin_uret.mjs            # ya da: node kokpit/_beyin_uret.mjs <pkg klasörü>
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { agiEgit, beyinEgit, dogruluk, ornekler } from "./niyet_beyni.js";

const pkg = resolve(process.argv[2] || fileURLToPath(new URL("../playground/pkg", import.meta.url)));
const mod = await import(pathToFileURL(`${pkg}/turk.js`));
await mod.default({ module_or_path: readFileSync(`${pkg}/turk_bg.wasm`) });

// 5 katlı çapraz doğrulama: her cümle, onu görmemiş bir ağla sınanır
const liste = ornekler();
let toplam = 0;
for (let kat = 0; kat < 5; kat++) {
  const { ag, vektor } = agiEgit(mod.AlperBeyin, liste.filter((_, i) => i % 5 !== kat));
  const d = dogruluk(ag, vektor, liste.filter((_, i) => i % 5 === kat));
  console.log(`kat ${kat + 1}: %${(d * 100).toFixed(1)}`);
  toplam += d / 5;
}
const beyin = { ...beyinEgit(mod.AlperBeyin), ayrilan_dogruluk: Number(toplam.toFixed(4)) };
writeFileSync(new URL("./beyin.json", import.meta.url), JSON.stringify(beyin) + "\n");
console.log(`beyin.json: eğitim %${(beyin.final_accuracy * 100).toFixed(1)}, ayrılan %${(toplam * 100).toFixed(1)}`);
