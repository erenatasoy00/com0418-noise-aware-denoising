"""Gradio dashboard (SO5): upload a noisy photo -> the noise type is detected -> the best method
for that type cleans it. A second tab adds known noise to a clean photo, so PSNR / SSIM can be shown.

Usage:
    python -m src.app            # http://127.0.0.1:7860
    python -m src.app --share    # also a public *.gradio.live link (used on Colab)
"""
import argparse
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import skimage.data
from PIL import Image, ImageOps

from src.dncnn import DEVICE, nearest_sigma_model
from src.hybrid import (ALL_METHODS, NOISE_FLOOR, SP_MIN_SHARE, SP_PURITY, SPECKLE_SLOPE, apply_method, quantize,
                        run, shrink, to_float)
from src.metrics import psnr, ssim, timed
from src.noise import add_noise, make_seed

WORK_DIR = Path(tempfile.gettempdir()) / "com0418_dashboard"

NOISE_TR = {"gaussian": "Gauss gürültüsü", "sp": "Tuz-biber gürültüsü", "speckle": "Speckle (benek) gürültüsü",
            "none": "Belirgin gürültü yok"}
METHOD_TR = {"mean": "Ortalama filtre", "gaussian": "Gauss filtresi", "median": "Medyan filtre",
             "adaptive_median": "Uyarlamalı medyan", "bilateral": "Bilateral filtre", "wiener": "Wiener filtresi",
             "wavelet": "Dalgacık (BayesShrink)", "nlm": "NLM (Non-Local Means)", "bm3d": "BM3D",
             "dncnn_sigma": "DnCNN (σ'ya özel)", "dncnn_blind": "DnCNN (kör)"}
TEST_NOISE = [("Gauss σ = 15", "gaussian", 15), ("Gauss σ = 25", "gaussian", 25),
              ("Gauss σ = 35 (görülmemiş seviye)", "gaussian", 35), ("Gauss σ = 50", "gaussian", 50),
              ("Tuz-biber %5", "sp", 0.05), ("Tuz-biber %10", "sp", 0.10),
              ("Tuz-biber %15 (görülmemiş seviye)", "sp", 0.15), ("Tuz-biber %20", "sp", 0.20),
              ("Speckle 0,02", "speckle", 0.02), ("Speckle 0,05", "speckle", 0.05),
              ("Speckle 0,07 (görülmemiş seviye)", "speckle", 0.07), ("Speckle 0,10", "speckle", 0.10)]
DEVICE_TR = "GPU" if DEVICE.type == "cuda" else "CPU"

CSS = """
.result-card {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 16px 20px;
              background: var(--background-fill-secondary);}
.result-grid {display: grid; grid-template-columns: 1fr 1fr; gap: 14px 28px;}
.result-card .k {font-size: 13px; color: var(--body-text-color-subdued); margin-bottom: 2px;}
.result-card .v {font-size: 22px; font-weight: 600; line-height: 1.25;}
.result-card .s {font-size: 14px; color: var(--body-text-color-subdued); margin-top: 2px;}
.result-card .why {margin: 14px 0 0; font-size: 15px; line-height: 1.45;}
.result-card .note {margin: 8px 0 0; font-size: 14px; color: var(--body-text-color-subdued);}
.result-card .ok {color: #1a7f37;} .result-card .bad {color: #c62828;}
.placeholder {color: var(--body-text-color-subdued); font-size: 15px;}
"""
PLACEHOLDER = ('<p class="placeholder">Gürültülü bir fotoğraf yükleyin ya da bir örneğe tıklayın; '
               'sonuç burada görünecek.</p>')


def tr(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def to_u8(img):
    return np.uint8(np.round(np.clip(img, 0, 1) * 255))


def load(path):
    """Read the uploaded file as it is (no re-encoding) and turn phone photos upright."""
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode not in ("1", "L", "LA", "RGB", "RGBA", "I;16"):
        im = im.convert("RGBA" if im.mode == "P" or "A" in im.mode else "RGB")
    return to_float(np.asarray(im))


def save_png(img, prefix):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    path = tempfile.NamedTemporaryFile(dir=WORK_DIR, prefix=prefix, suffix=".png", delete=False).name
    Image.fromarray(to_u8(img)).save(path)
    return path


def level_text(noise, level):
    if noise == "gaussian":
        return f"σ ≈ {level:.0f} (0–255 ölçeğinde)"
    if noise == "sp":
        return f"bozuk piksel oranı ≈ %{level * 100:.0f}"
    if noise == "speckle":
        return f"varyans ≈ {tr(level, 3)}"
    return f"gürültü tabanı {tr(level, 1)} (eşik {NOISE_FLOOR:g})"


def why_text(r, auto):
    if not auto:
        return "Yöntem elle seçildi."
    method = r["method"]
    if method is None:
        return ("Fotoğrafta belirgin gürültü bulunamadı, bu yüzden fotoğraf değiştirilmedi. "
                "İsterseniz Yöntem listesinden bir yöntemi elle seçebilirsiniz.")
    if method == "adaptive_median":
        return ("Tuz-biberde Set12'deki en iyi yöntem. Yalnızca bozuk pikselleri komşularının medyanıyla "
                "değiştirir, sağlam piksellere dokunmaz.")
    if method == "median":
        return ("Noktalar JPEG sıkıştırmasıyla bulanmış. Bu durumda uyarlamalı medyan bozuk pikselleri "
                "tanıyamıyor; basit medyan daha iyi sonuç veriyor (Set12, JPEG: 28,2 dB'ye karşı 23,6 dB).")
    if method == "dncnn_sigma":
        model = nearest_sigma_model(r["level"] / 255).split("_")[1]
        return (f"Gauss gürültüsünde Set12'deki en iyi yöntem. Tahmin edilen seviyeye en yakın model "
                f"(σ = {model} için eğitilmiş DnCNN) kullanıldı.")
    return "Speckle gürültüsünde Set12'deki en iyi yöntem: gürültü seviyesini bilmeden çalışan DnCNN modeli."


def card(r, original_shape, auto=True, truth=None):
    noise = r["noise"]
    method = METHOD_TR.get(r["method"], "Yok (fotoğraf değiştirilmedi)")
    truth_html = ""
    if truth is not None:
        ok = noise == truth
        truth_html = (f'<div class="s {"ok" if ok else "bad"}">{"Doğru" if ok else "Yanlış"} tanındı '
                      f"(eklenen: {NOISE_TR[truth]})</div>")
    notes = []
    if r["resized"]:
        (h, w), (h2, w2) = original_shape[:2], r["input"].shape[:2]
        notes.append(f"Fotoğraf {w}×{h} pikseldi; işlem süresi için {w2}×{h2} boyutuna küçültüldü ({DEVICE_TR}).")
    if r["input"].ndim == 3:
        notes.append("Renkli fotoğraf: ölçüler ve yöntem her renk kanalına ayrı uygulandı.")
    return (f'<div class="result-card"><div class="result-grid">'
            f'<div><div class="k">Algılanan gürültü</div><div class="v">{NOISE_TR[noise]}</div>'
            f'<div class="s">{level_text(noise, r["level"])}</div>{truth_html}</div>'
            f'<div><div class="k">{"Seçilen yöntem" if auto else "Elle seçilen yöntem"}</div>'
            f'<div class="v">{method}</div><div class="s">{tr(r["seconds"])} sn · {DEVICE_TR}</div></div></div>'
            f'<p class="why">{why_text(r, auto)}</p>'
            + "".join(f'<p class="note">{n}</p>' for n in notes) + "</div>")


def evidence(r):
    f = r["features"]
    return "\n".join([
        "| Ölçü | Değer | Kural |", "|---|---|---|",
        f"| Güçlü aykırı piksellerin (3×3 medyandan farkı > 0,3) siyah/beyaz olanlarının payı | {tr(f['purity'])} "
        f"| > {tr(SP_PURITY, 3)} ve |",
        f"| Siyah/beyaz aykırı piksellerin fotoğraftaki oranı | %{tr(f['impulses'] * 100)} "
        f"| > %{tr(SP_MIN_SHARE * 100, 1)} ise **tuz-biber** |",
        f"| Gürültü tabanı: en düz bölgelerdeki gürültü (0–255) | {tr(f['floor'], 1)} "
        f"| < {NOISE_FLOOR:g} ise **gürültü yok** |",
        f"| Parlaklık eğimi: gürültü parlak yerlerde güçleniyor mu | {tr(f['slope'])} "
        f"| > {tr(SPECKLE_SLOPE, 3)} ise **speckle**, değilse **Gauss** |",
        "", "Kurallar yukarıdan aşağı uygulanır. Eşikler yalnızca doğrulama fotoğraflarında (Set12 + BSD400) "
        "belirlendi. Renkli fotoğraflarda değer, üç kanalın ortancasıdır."])


def clean_photo(path, method):
    if path is None:
        return PLACEHOLDER, None, gr.DownloadButton(visible=False), ""
    img = load(path)
    try:
        r = run(img, method)
    except ValueError as e:
        raise gr.Error(f"Bu fotoğraf işlenemedi: {e}")
    return (card(r, img.shape, auto=method == "auto"), (to_u8(r["input"]), to_u8(r["output"])),
            gr.DownloadButton(value=save_png(r["output"], "temiz_"), visible=True), evidence(r))


def test_photo(path, noise_label, compare):
    if path is None:
        raise gr.Error("Önce temiz bir fotoğraf yükleyin.")
    _, noise_type, level = next(n for n in TEST_NOISE if n[0] == noise_label)
    clean = shrink(load(path))  # same size for the clean, noisy and denoised image
    noisy = quantize(add_noise(clean, noise_type, level, make_seed("dashboard", noise_type, level)))
    r = run(noisy)
    metrics = "\n".join([
        "| | PSNR (dB) | SSIM |", "|---|---|---|",
        f"| Gürültülü | {tr(psnr(clean, noisy))} | {tr(ssim(clean, noisy), 3)} |",
        f"| Temizlenmiş | **{tr(psnr(clean, r['output']))}** | **{tr(ssim(clean, r['output']), 3)}** |"])
    table = gr.Dataframe(visible=False)
    if compare:
        rows = []
        for name in ALL_METHODS:
            out, ms = timed(apply_method, noisy, name)
            label = METHOD_TR[name] + ("  ← sistemin seçimi" if name == r["method"] else "")
            rows.append((label, psnr(clean, out), ssim(clean, out), round(ms)))
        df = pd.DataFrame(rows, columns=["Yöntem", "PSNR (dB)", "SSIM", "Süre (ms)"])
        df = df.sort_values("PSNR (dB)", ascending=False).reset_index(drop=True)
        df["PSNR (dB)"], df["SSIM"] = df["PSNR (dB)"].map(tr), df["SSIM"].map(lambda v: tr(v, 3))
        df.insert(0, "Sıra", range(1, len(df) + 1))
        table = gr.Dataframe(value=df, visible=True)
    return (save_png(noisy, "gurultulu_"), card(r, noisy.shape, truth=noise_type),
            (to_u8(noisy), to_u8(r["output"])), metrics, table)


def make_examples():
    """Noisy and clean sample photos made from images that ship with scikit-image."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    clean = {"kamera": skimage.data.camera(), "astronot": skimage.data.astronaut(),
             "kahve": skimage.data.coffee(), "kedi": skimage.data.chelsea()}
    noisy = [("kamera", "gaussian", 25, "kamera_gauss25"), ("kahve", "sp", 0.10, "kahve_tuzbiber10"),
             ("kedi", "speckle", 0.05, "kedi_speckle005"), ("astronot", "gaussian", 15, "astronot_gauss15"),
             ("kamera", "sp", 0.05, "kamera_tuzbiber5"), ("kedi", None, 0, "kedi_temiz")]
    examples_noisy = []
    for name, noise_type, level, file in noisy:
        img = to_float(clean[name])
        if noise_type:
            img = add_noise(img, noise_type, level, make_seed(name, noise_type, level))
        Image.fromarray(to_u8(img)).save(WORK_DIR / f"{file}.png")
        examples_noisy.append([str(WORK_DIR / f"{file}.png")])
    examples_clean = []
    for name, img in clean.items():
        Image.fromarray(img).save(WORK_DIR / f"{name}_temiz.png")
        examples_clean.append([str(WORK_DIR / f"{name}_temiz.png")])
    return examples_noisy, examples_clean


def build():
    examples_noisy, examples_clean = make_examples()
    with gr.Blocks(title="Gürültü Tipine Duyarlı Görüntü Temizleme") as demo:
        gr.Markdown("# Gürültü Tipine Duyarlı Görüntü Temizleme\n"
                    "Gürültülü bir fotoğraf yükleyin. Sistem gürültünün türünü (Gauss, tuz-biber ya da speckle) "
                    "kendisi bulur, o tür için en iyi yöntemi seçer ve temizlenmiş fotoğrafı verir.")
        with gr.Tab("Fotoğraf temizle"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    photo = gr.Image(label="Gürültülü fotoğraf", type="filepath", image_mode=None, format="png",
                                     sources=["upload", "clipboard"], height=360)
                    method = gr.Dropdown([("Otomatik (önerilen)", "auto")] + [(METHOD_TR[m], m) for m in ALL_METHODS],
                                         value="auto", label="Yöntem",
                                         info="Otomatik: gürültü türü bulunur ve o tür için en iyi yöntem seçilir.")
                    gr.Examples(examples_noisy, inputs=photo, label="Örnek fotoğraflar (tıklayın)")
                with gr.Column(scale=7):
                    result = gr.HTML(PLACEHOLDER)
                    slider = gr.ImageSlider(label="Önce / sonra (ortadaki çizgiyi kaydırın)", type="numpy",
                                            format="png", height=420, interactive=False)
                    download = gr.DownloadButton("Temiz fotoğrafı indir (PNG)", visible=False)
                    with gr.Accordion("Neden bu karar? Ölçülen değerler", open=False):
                        proof = gr.Markdown()
            outputs = [result, slider, download, proof]
            photo.change(clean_photo, [photo, method], outputs)
            method.change(clean_photo, [photo, method], outputs)

        with gr.Tab("Test: temiz fotoğrafa gürültü ekle"):
            gr.Markdown("Temiz bir fotoğrafa bilinen bir gürültü eklenir, sonra otomatik sistem temizler. "
                        "Gerçek tür bilindiği için tanımanın doğruluğu ve PSNR / SSIM görülebilir.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    clean_in = gr.Image(label="Temiz fotoğraf", type="filepath", image_mode=None, format="png",
                                        sources=["upload", "clipboard"], height=300)
                    noise_in = gr.Dropdown([n[0] for n in TEST_NOISE], value="Gauss σ = 25", label="Eklenecek gürültü")
                    compare = gr.Checkbox(label="Tüm 11 yöntemle karşılaştır (BM3D yüzünden birkaç saniye sürer)")
                    run_test = gr.Button("Gürültü ekle ve temizle", variant="primary")
                    gr.Examples(examples_clean, inputs=clean_in, label="Örnek temiz fotoğraflar")
                with gr.Column(scale=7):
                    test_card = gr.HTML()
                    test_slider = gr.ImageSlider(label="Gürültülü / temizlenmiş", type="numpy", format="png",
                                                 height=380, interactive=False)
                    test_metrics = gr.Markdown()
                    test_table = gr.Dataframe(visible=False, interactive=False, label="Tüm yöntemler (PSNR'ye göre)")
                    noisy_file = gr.File(label="Gürültülü fotoğrafı indir (1. sekmede deneyebilirsiniz)")
            run_test.click(test_photo, [clean_in, noise_in, compare],
                           [noisy_file, test_card, test_slider, test_metrics, test_table])

        gr.Markdown(f"En iyi sonuç için PNG yükleyin. JPEG sıkıştırması gürültünün izini değiştirir; özellikle "
                    f"renkli JPEG'de tuz-biber tanınmayabilir. Çalışma ortamı: {DEVICE_TR}. COM0418 dönem projesi.")
    return demo


def launch(share=False, port=None, **kwargs):
    demo = build()
    demo.queue(default_concurrency_limit=1)
    return demo.launch(share=share, server_port=port, theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
                       css=CSS, allowed_paths=[str(WORK_DIR)], **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    launch(share=args.share, port=args.port)
