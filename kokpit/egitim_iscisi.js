// ALPER'i arka planda eğitir; sayfa bu sırada donmaz.
import baslat, { AlperBeyin } from "../playground/pkg/turk.js";
import { beyinEgit } from "./niyet_beyni.js";

self.onmessage = async ({ data }) => {
  try {
    await baslat();
    self.postMessage({ beyin: beyinEgit(AlperBeyin, data.ogretilen) });
  } catch (e) {
    self.postMessage({ hata: String(e?.message || e) });
  }
};
