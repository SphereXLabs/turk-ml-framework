//! VS Code eklentisinin dilbilgisi dildeki bütün adları tanımalı.

use turk::betik::{DSL_KOMUTLARI, YERLESIK_ISLEVLER};

#[test]
fn dilbilgisi_dildeki_adlari_tanir() {
    let yol = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/editors/vscode-turk/syntaxes/turk.tmLanguage.json"
    );
    // crates.io paketinde editör eklentisi yok
    let Ok(metin) = std::fs::read_to_string(yol) else {
        return;
    };
    let dilbilgisi: serde_json::Value = serde_json::from_str(&metin).unwrap();
    let metin = dilbilgisi["repository"].to_string();
    let adlar: std::collections::HashSet<&str> = metin.split(['(', '|', ')', '"']).collect();
    let anahtarlar = [
        "eğer", "değilse", "her", "için", "tekrarla", "iken", "işlev", "döndür", "kır", "devam",
        "dene", "yakala", "kullan", "yapı", "ve", "veya", "değil", "doğru", "yanlış", "yok",
    ];
    let eksik: Vec<&str> = DSL_KOMUTLARI
        .iter()
        .chain(YERLESIK_ISLEVLER)
        .chain(&anahtarlar)
        .copied()
        .filter(|a| !adlar.contains(a))
        .collect();
    assert!(eksik.is_empty(), "VS Code dilbilgisinde eksik: {eksik:?}");
}
