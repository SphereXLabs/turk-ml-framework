/* tslint:disable */
/* eslint-disable */

/**
 * ALPER niyet / teşhis beyni — `Sequential` çok sınıflı sınıflandırıcı (WASM).
 *
 * Harici LLM API’si yoktur; BoW/TF-IDF vektörleri doğrudan bu ağa beslenir.
 */
export class AlperBeyin {
    free(): void;
    [Symbol.dispose](): void;
    cikti_boyutu(): number;
    /**
     * Düz JSON matrisleriyle eğit: `x` = [n][input_dim], `y` = [n][output_dim] one-hot.
     */
    egit(x_json: string, y_json: string, epochs: number, batch_size: number): any;
    girdi_boyutu(): number;
    /**
     * Eğitilmiş ALPER ağırlıklarını kompakt JSON olarak döndürür (localStorage önbellek).
     */
    model_json(): string;
    /**
     * `input_dim` özellik, `output_dim` sınıf (one-hot) için MLP oluşturur.
     * `ogrenme_orani` verilmezse 0.003 kullanılır.
     */
    constructor(input_dim: number, output_dim: number, ogrenme_orani?: number | null);
    /**
     * Tek BoW/TF-IDF vektörü → niyet indeksi + softmax güven.
     */
    niyet_tahmin(x_json: string): string;
    /**
     * `model_json` çıktısından ALPER beynini geri yükler (eğitim atlanır).
     */
    static yukle_json(model_json: string): AlperBeyin;
}

/**
 * Tarayıcıda TÜRK DSL çalıştırıcı.
 */
export class TurkWasmRunner {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * `.turk` DSL kodunu satır satır çalıştırır.
     *
     * Dönüş: `{ logs, metrics, model_summary, input_dim, output_dim }`
     */
    calistir_kod(kod: string): any;
    /**
     * Eğitilmiş modelin çıktı boyutu (yoksa 0).
     */
    cikti_boyutu(): number;
    /**
     * Eğitilmiş modelin girdi boyutu (yoksa 0).
     */
    girdi_boyutu(): number;
    /**
     * Eğitilmiş model ağırlıklarını pretty JSON olarak döndürür (tarayıcıda indirme için).
     */
    model_json(): string;
    /**
     * Yeni WASM koşucu.
     */
    constructor();
    /**
     * JS uyumluluk takma adı — `tahmin_et` ile aynı.
     */
    predict(inputs_json: string): string;
    /**
     * Kullanıcı girdileri üzerinde canlı çıkarım (`set_training(false)`).
     *
     * `inputs_json`: örn. `"[1.0, 0.0]"` — model girdi boyutuna eşit uzunlukta sayı dizisi.
     * Dönüş JSON: `{ outputs, predicted_class, confidence, label }`
     */
    tahmin_et(inputs_json: string): string;
}

/**
 * Paket sürümü; sayfalar elle yazılmış bir sürüm yerine bunu gösterir.
 */
export function turk_surumu(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_alperbeyin_free: (a: number, b: number) => void;
    readonly __wbg_turkwasmrunner_free: (a: number, b: number) => void;
    readonly alperbeyin_cikti_boyutu: (a: number) => number;
    readonly alperbeyin_egit: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly alperbeyin_girdi_boyutu: (a: number) => number;
    readonly alperbeyin_model_json: (a: number, b: number) => void;
    readonly alperbeyin_new: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly alperbeyin_niyet_tahmin: (a: number, b: number, c: number, d: number) => void;
    readonly alperbeyin_yukle_json: (a: number, b: number, c: number) => void;
    readonly turk_surumu: (a: number) => void;
    readonly turkwasmrunner_calistir_kod: (a: number, b: number, c: number, d: number) => void;
    readonly turkwasmrunner_cikti_boyutu: (a: number) => number;
    readonly turkwasmrunner_girdi_boyutu: (a: number) => number;
    readonly turkwasmrunner_model_json: (a: number, b: number) => void;
    readonly turkwasmrunner_new: () => number;
    readonly turkwasmrunner_predict: (a: number, b: number, c: number, d: number) => void;
    readonly turkwasmrunner_tahmin_et: (a: number, b: number, c: number, d: number) => void;
    readonly __wbindgen_export: (a: number, b: number) => number;
    readonly __wbindgen_export2: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_export3: (a: number, b: number, c: number) => void;
    readonly __wbindgen_export4: (a: number) => void;
    readonly __wbindgen_export5: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export6: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
