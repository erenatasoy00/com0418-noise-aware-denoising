"""Gradio dashboard (SO5): upload a noisy photo or a short video -> the noise type is detected -> the best
method for that type cleans it. Two test tabs add known noise to a clean photo (so PSNR / SSIM can be shown) or to a
chosen part of a clean video (so the added and the detected parts can be compared).
The interface is available in English and Turkish (switch at the top right).

Usage:
    python -m src.app            # http://127.0.0.1:7860
    python -m src.app --share    # also a public *.gradio.live link (used on Colab)
"""
import argparse
import base64
import io
import re
import shutil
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
from src.periodic import AMP_MIN, PEAK_MIN, add_periodic, find_peaks, spectrum_image
from src.video import ASSETS, make_demo_video, process_video

WORK_DIR = Path(tempfile.gettempdir()) / "com0418_dashboard"
DEFAULT_LANG = "en"
DEVICE_NAME = "GPU" if DEVICE.type == "cuda" else "CPU"
TEST_NOISE = [("gaussian", 15), ("gaussian", 25), ("gaussian", 35), ("gaussian", 50), ("sp", 0.05), ("sp", 0.10),
              ("sp", 0.15), ("sp", 0.20), ("speckle", 0.02), ("speckle", 0.05), ("speckle", 0.07), ("speckle", 0.10),
              ("periodic", 0.10), ("periodic", 0.15), ("periodic", 0.20), ("periodic", 0.30)]
UNSEEN = {("gaussian", 35), ("sp", 0.15), ("speckle", 0.07), ("periodic", 0.15)}

TEXT = {
    "en": {
        "title": "Noise-Type-Aware Image Denoising",
        "subtitle": "Upload a noisy photo or video. The system finds the noise type (Gaussian, salt & pepper, speckle or "
                    "periodic) by itself and cleans it with the method that works best for that type.",
        "steps": ["Upload a photo or a video", "The noise type is detected", "The best method cleans it"],
        "tab1": "Photo", "tab_video": "Video", "tab2": "Test: photo + noise", "tab_vtest": "Test: video + noise",
        "noisy_photo": "Noisy photo", "method": "Method", "auto": "Automatic (recommended)",
        "method_info": "Automatic: the noise type is detected and the best method for that type is used.",
        "slider": "Before / after (drag the line)", "download": "Download the clean photo (PNG)",
        "why_box": "Why this decision? Measured values",
        "test_intro": "Known noise is added to a clean photo, then the automatic system cleans it. Because the true type "
                      "is known, the detection and PSNR / SSIM can be checked.",
        "clean_photo": "Clean photo", "noise_to_add": "Noise to add",
        "compare": "Compare with all methods (takes a few seconds because of BM3D)",
        "run_test": "Add noise and clean", "test_slider": "Noisy / cleaned", "table": "All methods (sorted by PSNR)",
        "noisy_file": "Download the noisy photo (you can try it in the Photo tab)",
        "footer": "Upload PNG photos for best results: JPEG compression changes the fingerprint of the noise. Running on "
                  "{device}. COM0418 Image Processing term project.",
        "placeholder": "Upload a noisy photo or click an example. The result will appear here.",
        "detected": "Detected noise", "chosen": "Chosen method", "chosen_manual": "Manually chosen method",
        "time": "Processing time", "unchanged": "None (photo unchanged)", "correct": "Detected correctly",
        "wrong": "Detected wrongly", "added": "added", "sec": "s",
        "resized": "The photo was {w}×{h} pixels; it was reduced to {w2}×{h2} to keep the processing time short ({device}).",
        "colour": "Colour photo: the measurements and the method were applied to each colour channel.",
        "noise": {"gaussian": "Gaussian noise", "sp": "Salt & pepper noise", "speckle": "Speckle noise",
                  "periodic": "Periodic (sinusoidal) noise", "none": "No visible noise"},
        "found": "Found <b>{noise}</b> ({level}) → removed with <b>{method}</b>.",
        "found_none": "No visible noise was found, so the photo was left unchanged.",
        "found_manual": "Processed with <b>{method}</b> (chosen manually).",
        "spectrum": "Fourier spectrum: the removed peaks are circled",
        "level": {"gaussian": "σ ≈ {v:.0f} (0–255 scale)", "sp": "share of corrupted pixels ≈ {p:.0f}%",
                  "speckle": "variance ≈ {v}", "none": "noise floor {v} (threshold {t:g})",
                  "periodic": "stripes of ≈ {a:.0f} grey levels, period ≈ {per} px"},
        "why": {"manual": "The method was chosen manually.",
                "notch": "Periodic noise shows up as isolated bright peaks in the Fourier spectrum (circled below). "
                         "A notch filter removes only these peaks in the frequency domain and keeps the rest of the "
                         "image (Gonzalez & Woods, Ch. 5).",
                "none": "No visible noise was found, so the photo was not changed. You can still choose a method in "
                        "the Method list.",
                "adaptive_median": "The best method for salt & pepper noise on Set12. It replaces only the corrupted "
                                   "pixels with the median of their neighbours and keeps the intact pixels.",
                "median": "The impulses were smeared by JPEG compression. The adaptive median filter no longer "
                          "recognises them, and the plain median filter works better (Set12, JPEG: 28.2 dB vs. 23.6 dB).",
                "dncnn_sigma": "The best method for Gaussian noise on Set12. The model nearest to the estimated level "
                               "(DnCNN trained for σ = {model}) was used.",
                "dncnn_blind": "The best method for speckle noise on Set12: the DnCNN model that works without knowing "
                               "the noise level."},
        "evidence": ["| Measurement | Value | Rule |",
                     "Share of strong outliers (more than 0.3 from the 3×3 median) that are black or white",
                     "> {p} and", "Share of black/white outliers in the photo", "> {s}% → **salt & pepper**",
                     "Noise floor: noise in the flattest regions (0–255)", "< {f} → **no visible noise**",
                     "Brightness slope: does the noise grow in bright regions?",
                     "> {sl} → **speckle**, otherwise **Gaussian**",
                     "The rules are applied from top to bottom. The thresholds were set on validation photos only "
                     "(Set12 + BSD400). For colour photos the value is the median of the three channels."],
        "metrics": ["Noisy", "Cleaned"], "columns": ["Rank", "Method", "PSNR (dB)", "SSIM", "Time (ms)"],
        "mark": "  ← system's choice", "need_clean": "Upload a clean photo first.", "need_video": "Upload a video first.",
        "error": "This file could not be processed: {e}",
        "methods": {"mean": "Mean filter", "gaussian": "Gaussian filter", "median": "Median filter",
                    "adaptive_median": "Adaptive median", "bilateral": "Bilateral filter", "wiener": "Wiener filter",
                    "wavelet": "Wavelet", "nlm": "NLM (non-local means)", "bm3d": "BM3D",
                    "dncnn_sigma": "DnCNN (σ-specific)", "dncnn_blind": "DnCNN (blind)",
                    "notch": "Notch filter (frequency domain)", "temporal_nlm": "Temporal NLM (neighbouring frames)"},
        "test_noise": {"gaussian": "Gaussian σ = {v:g}", "sp": "Salt & pepper {p:.0f}%", "speckle": "Speckle {v:.2f}",
                       "periodic": "Periodic (sinusoidal), amplitude {v:.2f}"},
        "unseen": " (unseen level)",
        "noisy_video": "Noisy video", "run_video": "Clean the video", "video_result": "Noisy  |  cleaned",
        "video_info": "Short videos up to 20 s; frames are reduced to 640 px. Every frame is checked, and frames "
                      "without noise are left unchanged. Gaussian and speckle frames use DnCNN and are slow without a GPU.",
        "download_video": "Download the cleaned video (MP4)",
        "video_placeholder": "Upload a short video or click the example. The noise timeline will appear here.",
        "vt_intro": "Known noise is added to a chosen part of a clean video, then the automatic system checks every frame "
                    "and cleans it. The two timelines show the added and the detected parts.",
        "clean_video": "Clean video", "run_vtest": "Add noise and clean", "need_clean_video": "Upload a clean video first.",
        "download_noisy_video": "Download the noisy video (you can try it in the Video tab)",
        "vt_info": "Start and end are given in % of the video. On a CPU, salt & pepper and periodic noise take seconds; "
                   "Gaussian and speckle noise use DnCNN and take several minutes for 10 s of video (much faster on a GPU).",
        "vt_placeholder": "Choose a clean video (or an example), the noise and the part of the video, then click the button.",
        "vt_noise": "Noise to add",
        "vt_from": "Noise starts at (%)", "vt_to": "Noise ends at (%)",
        "vt_order": "The noise must end after it starts.", "vt_title": "Test result",
        "vt_added": "added {noise} between {a} and {b} s",
        "vt_stats": ["Frames labelled correctly", "PSNR of the noisy frames", "PSNR after cleaning"],
        "vt_rows": ["Added", "Detected"],
        "stats": ["Duration", "Frames", "Noisy frames", "Processing time"], "timeline": "Noise timeline",
        "working": "Checking and cleaning the frames",
        "overlay": {"noisy": "Noisy input", "clean": "Cleaned",
                    "noise": {"sp": "Salt & pepper", "gaussian": "Gaussian", "speckle": "Speckle",
                              "periodic": "Periodic", "none": "No visible noise"},
                    "methods": {"adaptive_median": "adaptive median", "median": "median", "dncnn_sigma": "DnCNN-σ",
                                "dncnn_blind": "DnCNN-B", "notch": "notch filter", "temporal_nlm": "temporal NLM"}},
        "periodic_row": ["Strongest isolated Fourier peak / amplitude of its sinusoid", "> {p} and > {a} grey levels → **periodic**"],
    },
    "tr": {
        "title": "Gürültü Tipine Duyarlı Görüntü Temizleme",
        "subtitle": "Gürültülü bir fotoğraf ya da video yükleyin. Sistem gürültünün türünü (Gauss, tuz-biber, speckle ya "
                    "da periyodik) kendisi bulur ve o tür için en iyi çalışan yöntemle temizler.",
        "steps": ["Fotoğraf ya da video yükleyin", "Gürültü türü bulunur", "En iyi yöntem temizler"],
        "tab1": "Fotoğraf", "tab_video": "Video", "tab2": "Test: fotoğraf + gürültü", "tab_vtest": "Test: video + gürültü",
        "noisy_photo": "Gürültülü fotoğraf", "method": "Yöntem", "auto": "Otomatik (önerilen)",
        "method_info": "Otomatik: gürültü türü bulunur ve o tür için en iyi yöntem seçilir.",
        "slider": "Önce / sonra (ortadaki çizgiyi kaydırın)", "download": "Temiz fotoğrafı indir (PNG)",
        "why_box": "Neden bu karar? Ölçülen değerler",
        "test_intro": "Temiz bir fotoğrafa bilinen bir gürültü eklenir, sonra otomatik sistem temizler. Gerçek tür "
                      "bilindiği için tanımanın doğruluğu ve PSNR / SSIM görülebilir.",
        "clean_photo": "Temiz fotoğraf", "noise_to_add": "Eklenecek gürültü",
        "compare": "Tüm yöntemlerle karşılaştır (BM3D yüzünden birkaç saniye sürer)",
        "run_test": "Gürültü ekle ve temizle", "test_slider": "Gürültülü / temizlenmiş",
        "table": "Tüm yöntemler (PSNR'ye göre)", "noisy_file": "Gürültülü fotoğrafı indir (Fotoğraf sekmesinde deneyebilirsiniz)",
        "footer": "En iyi sonuç için PNG fotoğraf yükleyin: JPEG sıkıştırması gürültünün izini değiştirir. Çalışma "
                  "ortamı: {device}. COM0418 Görüntü İşleme dönem projesi.",
        "placeholder": "Gürültülü bir fotoğraf yükleyin ya da bir örneğe tıklayın. Sonuç burada görünecek.",
        "detected": "Algılanan gürültü", "chosen": "Seçilen yöntem", "chosen_manual": "Elle seçilen yöntem",
        "time": "İşlem süresi", "unchanged": "Yok (fotoğraf değiştirilmedi)", "correct": "Doğru tanındı",
        "wrong": "Yanlış tanındı", "added": "eklenen", "sec": "sn",
        "resized": "Fotoğraf {w}×{h} pikseldi; işlem süresi için {w2}×{h2} boyutuna küçültüldü ({device}).",
        "colour": "Renkli fotoğraf: ölçüler ve yöntem her renk kanalına ayrı uygulandı.",
        "noise": {"gaussian": "Gauss gürültüsü", "sp": "Tuz-biber gürültüsü", "speckle": "Speckle (benek) gürültüsü",
                  "periodic": "Periyodik (sinüs) gürültü", "none": "Belirgin gürültü yok"},
        "found": "<b>{noise}</b> bulundu ({level}) → <b>{method}</b> ile temizlendi.",
        "found_none": "Belirgin gürültü bulunamadı; fotoğraf olduğu gibi bırakıldı.",
        "found_manual": "<b>{method}</b> ile işlendi (elle seçildi).",
        "spectrum": "Fourier spektrumu: silinen tepeler daire içinde",
        "level": {"gaussian": "σ ≈ {v:.0f} (0–255 ölçeğinde)", "sp": "bozuk piksel oranı ≈ %{p:.0f}",
                  "speckle": "varyans ≈ {v}", "none": "gürültü tabanı {v} (eşik {t:g})",
                  "periodic": "≈ {a:.0f} gri seviyelik çizgiler, periyot ≈ {per} piksel"},
        "why": {"manual": "Yöntem elle seçildi.",
                "notch": "Periyodik gürültü Fourier spektrumunda tek başına duran parlak tepeler olarak görünür "
                         "(aşağıda daire içinde). Çentik (notch) filtre frekans alanında yalnızca bu tepeleri siler, "
                         "görüntünün geri kalanını korur (Gonzalez & Woods, 5. bölüm).",
                "none": "Fotoğrafta belirgin gürültü bulunamadı, bu yüzden fotoğraf değiştirilmedi. İsterseniz Yöntem "
                        "listesinden bir yöntemi elle seçebilirsiniz.",
                "adaptive_median": "Tuz-biberde Set12'deki en iyi yöntem. Yalnızca bozuk pikselleri komşularının "
                                   "medyanıyla değiştirir, sağlam piksellere dokunmaz.",
                "median": "Noktalar JPEG sıkıştırmasıyla bulanmış. Bu durumda uyarlamalı medyan bozuk pikselleri "
                          "tanıyamıyor; basit medyan daha iyi sonuç veriyor (Set12, JPEG: 28,2 dB'ye karşı 23,6 dB).",
                "dncnn_sigma": "Gauss gürültüsünde Set12'deki en iyi yöntem. Tahmin edilen seviyeye en yakın model "
                               "(σ = {model} için eğitilmiş DnCNN) kullanıldı.",
                "dncnn_blind": "Speckle gürültüsünde Set12'deki en iyi yöntem: gürültü seviyesini bilmeden çalışan "
                               "DnCNN modeli."},
        "evidence": ["| Ölçü | Değer | Kural |",
                     "Güçlü aykırı piksellerin (3×3 medyandan farkı > 0,3) siyah/beyaz olanlarının payı",
                     "> {p} ve", "Siyah/beyaz aykırı piksellerin fotoğraftaki oranı", "> %{s} ise **tuz-biber**",
                     "Gürültü tabanı: en düz bölgelerdeki gürültü (0–255)", "< {f} ise **gürültü yok**",
                     "Parlaklık eğimi: gürültü parlak yerlerde güçleniyor mu", "> {sl} ise **speckle**, değilse **Gauss**",
                     "Kurallar yukarıdan aşağı uygulanır. Eşikler yalnızca doğrulama fotoğraflarında (Set12 + BSD400) "
                     "belirlendi. Renkli fotoğraflarda değer, üç kanalın ortancasıdır."],
        "metrics": ["Gürültülü", "Temizlenmiş"], "columns": ["Sıra", "Yöntem", "PSNR (dB)", "SSIM", "Süre (ms)"],
        "mark": "  ← sistemin seçimi", "need_clean": "Önce temiz bir fotoğraf yükleyin.",
        "need_video": "Önce bir video yükleyin.", "error": "Bu dosya işlenemedi: {e}",
        "methods": {"mean": "Ortalama filtre", "gaussian": "Gauss filtresi", "median": "Medyan filtre",
                    "adaptive_median": "Uyarlamalı medyan", "bilateral": "Bilateral filtre", "wiener": "Wiener filtresi",
                    "wavelet": "Dalgacık", "nlm": "NLM (Non-Local Means)", "bm3d": "BM3D",
                    "dncnn_sigma": "DnCNN (σ'ya özel)", "dncnn_blind": "DnCNN (kör)",
                    "notch": "Çentik (notch) filtre (frekans alanı)", "temporal_nlm": "Zamansal NLM (komşu kareler)"},
        "test_noise": {"gaussian": "Gauss σ = {v:g}", "sp": "Tuz-biber %{p:.0f}", "speckle": "Speckle {v:.2f}",
                       "periodic": "Periyodik (sinüs), genlik {v:.2f}"},
        "unseen": " (görülmemiş seviye)",
        "noisy_video": "Gürültülü video", "run_video": "Videoyu temizle", "video_result": "Gürültülü  |  temizlenmiş",
        "video_info": "20 saniyeye kadar kısa videolar; kareler 640 piksele küçültülür. Her kare kontrol edilir, "
                      "gürültüsüz kareler olduğu gibi bırakılır. Gauss ve speckle karelerinde DnCNN kullanılır; GPU "
                      "olmadan yavaştır.",
        "download_video": "Temiz videoyu indir (MP4)",
        "video_placeholder": "Kısa bir video yükleyin ya da örneğe tıklayın. Gürültü zaman çizelgesi burada görünecek.",
        "vt_intro": "Temiz bir videonun seçilen bir kısmına bilinen bir gürültü eklenir, sonra otomatik sistem her kareyi "
                    "kontrol edip temizler. İki zaman çizelgesi eklenen ve bulunan kısımları gösterir.",
        "clean_video": "Temiz video", "run_vtest": "Gürültü ekle ve temizle",
        "need_clean_video": "Önce temiz bir video yükleyin.",
        "download_noisy_video": "Gürültülü videoyu indir (Video sekmesinde deneyebilirsiniz)",
        "vt_info": "Başlangıç ve bitiş videonun %'si olarak verilir. CPU'da tuz-biber ve periyodik gürültü birkaç saniye "
                   "sürer; Gauss ve speckle gürültüsünde DnCNN kullanılır ve 10 sn'lik video birkaç dakika sürer (GPU'da "
                   "çok daha hızlı).",
        "vt_placeholder": "Temiz bir video (ya da bir örnek), gürültüyü ve videonun hangi kısmına ekleneceğini seçip "
                          "düğmeye basın.",
        "vt_noise": "Eklenecek gürültü",
        "vt_from": "Başlangıç (%)", "vt_to": "Bitiş (%)",
        "vt_order": "Gürültünün bitişi başlangıcından sonra olmalı.", "vt_title": "Test sonucu",
        "vt_added": "{a}–{b} sn arasına {noise} eklendi",
        "vt_stats": ["Doğru etiketlenen kare", "Gürültülü karelerin PSNR'si", "Temizlendikten sonra PSNR"],
        "vt_rows": ["Eklenen", "Bulunan"],
        "stats": ["Süre", "Kare", "Gürültülü kare", "İşlem süresi"], "timeline": "Gürültü zaman çizelgesi",
        "working": "Kareler kontrol ediliyor ve temizleniyor",
        "overlay": {"noisy": "Gürültülü", "clean": "Temizlenmiş",
                    "noise": {"sp": "Tuz-biber", "gaussian": "Gauss", "speckle": "Speckle", "periodic": "Periyodik",
                              "none": "Gürültü yok"},
                    "methods": {"adaptive_median": "uyarlamalı medyan", "median": "medyan", "dncnn_sigma": "DnCNN-σ",
                                "dncnn_blind": "DnCNN-B", "notch": "çentik filtre", "temporal_nlm": "zamansal NLM"}},
        "periodic_row": ["En güçlü tekil Fourier tepesi / sinüsünün genliği", "> {p} ve > {a} gri seviye ise **periyodik**"],
    },
}

CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;}
.app-header {display: flex; flex-direction: column; gap: 6px; padding: 6px 2px 2px;}
.app-title {font-size: 28px; font-weight: 700; line-height: 1.2; margin: 0;}
.app-sub {font-size: 15px; color: var(--body-text-color-subdued); margin: 0; max-width: 820px;}
.steps {display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px;}
.step {display: flex; align-items: center; gap: 10px; padding: 8px 14px; border-radius: 999px;
       border: 1px solid var(--border-color-primary); background: var(--background-fill-secondary); font-size: 14px;}
.step .n {display: inline-flex; width: 22px; height: 22px; border-radius: 50%; align-items: center;
          justify-content: center; font-size: 12px; font-weight: 700; color: #fff; background: #2a78d6;}
.result-card, .vcard {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 18px 20px;
                      background: var(--background-fill-secondary);}
.rc-top {display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px; margin-bottom: 14px;}
.rc-label {font-size: 13px; color: var(--body-text-color-subdued); width: 100%;}
.badge {display: inline-block; padding: 6px 14px; border-radius: 999px; color: #fff; font-weight: 600; font-size: 16px;}
.b-sp {background: #2a78d6;} .b-gaussian {background: #1baf7a;} .b-speckle {background: #eb6834;} .b-none {background: #7c8595;}
.b-periodic {background: #7b61d1;}
.summary {font-size: 17px; line-height: 1.45; margin: 0 0 14px; padding-bottom: 12px;
          border-bottom: 1px solid var(--border-color-primary);}
.spec {margin-top: 12px;} .spec img {border-radius: 8px; max-width: 260px; display: block; margin-top: 4px;}
.muted {color: var(--body-text-color-subdued); font-size: 14px;}
.result-grid {display: grid; grid-template-columns: 1fr 1fr; gap: 12px 24px;}
.k {font-size: 13px; color: var(--body-text-color-subdued); margin-bottom: 2px;}
.v {font-size: 20px; font-weight: 600; line-height: 1.25;}
.why {margin: 14px 0 0; font-size: 15px; line-height: 1.5;}
.note {margin: 8px 0 0; font-size: 14px; color: var(--body-text-color-subdued);}
.ok {color: #1a7f37; font-size: 14px; margin-top: 6px;} .bad {color: #c62828; font-size: 14px; margin-top: 6px;}
.placeholder {color: var(--body-text-color-subdued); font-size: 15px; padding: 18px 4px;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px;}
.stat {border-radius: 10px; padding: 10px 12px; background: var(--background-fill-primary);
       border: 1px solid var(--border-color-primary);}
.tl {display: flex; height: 26px; border-radius: 8px; overflow: hidden; margin: 6px 0 4px; gap: 2px;}
.tl .seg {height: 100%;}
.tl-axis {display: flex; justify-content: space-between; font-size: 12px; color: var(--body-text-color-subdued);}
.seglist {list-style: none; padding: 0; margin: 12px 0 0; display: flex; flex-direction: column; gap: 6px;}
.seglist li {display: flex; align-items: center; gap: 10px; font-size: 14px;}
.stats3 {grid-template-columns: repeat(3, 1fr); margin: 8px 0 14px;}
.test-head {font-size: 15px; margin: 16px 0 4px; padding-top: 14px; border-top: 1px solid var(--border-color-primary);}
.tlrow {display: flex; align-items: center; gap: 10px;} .tlrow .tl {flex: 1;}
.tll {width: 72px; flex: none; font-size: 13px; color: var(--body-text-color-subdued);}
.tl-axis.indent {margin-left: 82px;}
.dot {width: 12px; height: 12px; border-radius: 50%; display: inline-block; flex: none;}
"""


def num(x, digits, lang):
    text = f"{x:.{digits}f}"
    return text.replace(".", ",") if lang == "tr" else text


def pct(text, lang):
    return f"%{text}" if lang == "tr" else f"{text}%"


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


def header(lang):
    t = TEXT[lang]
    steps = "".join(f'<div class="step"><span class="n">{i}</span>{s}</div>' for i, s in enumerate(t["steps"], 1))
    return (f'<div class="app-header"><h1 class="app-title">{t["title"]}</h1><p class="app-sub">{t["subtitle"]}</p>'
            f'<div class="steps">{steps}</div></div>')


def method_choices(lang):
    t = TEXT[lang]
    return [(t["auto"], "auto")] + [(t["methods"][m], m) for m in ALL_METHODS]


def noise_label(n, lvl, lang):
    return TEXT[lang]["test_noise"][n].format(v=lvl, p=lvl * 100).replace(".", "," if lang == "tr" else ".")


def noise_choices(lang):
    t = TEXT[lang]
    return [(noise_label(n, lvl, lang) + (t["unseen"] if (n, lvl) in UNSEEN else ""), f"{n}|{lvl}")
            for n, lvl in TEST_NOISE]


def summary(r, original_shape, auto=True, truth=None):
    """The parts of a pipeline result that the cards need; kept per session so a language switch is instant."""
    spectrum = None
    if r["noise"] == "periodic" or r["method"] == "notch":  # show the spectrum with the removed peaks
        gray = r["input"].mean(axis=2) if r["input"].ndim == 3 else r["input"]
        buf = io.BytesIO()
        Image.fromarray(spectrum_image(gray, find_peaks(gray))).save(buf, format="PNG")
        spectrum = base64.b64encode(buf.getvalue()).decode()
    return dict(noise=r["noise"], level=r["level"], method=r["method"], seconds=r["seconds"], auto=auto,
                truth=truth, resized=r["resized"], original=original_shape[:2], shape=r["input"].shape,
                features=r["features"], spectrum=spectrum)


def card(sm, lang):
    t = TEXT[lang]
    noise, lv = sm["noise"], sm["level"]
    level = t["level"][noise].format(v=lv if noise == "gaussian" else num(lv, 3 if noise == "speckle" else 1, lang),
                                     p=lv * 100, t=NOISE_FLOOR, a=lv * 255,
                                     per=num(sm["features"].get("period", 0), 1, lang))
    if not sm["auto"]:
        why = t["why"]["manual"]
    elif sm["method"] is None:
        why = t["why"]["none"]
    else:
        model = nearest_sigma_model(lv / 255).split("_")[1] if sm["method"] == "dncnn_sigma" else ""
        why = t["why"][sm["method"]].format(model=model)
    truth = ""
    if sm["truth"] is not None:
        ok = noise == sm["truth"]
        truth = (f'<div class="{"ok" if ok else "bad"}">{t["correct"] if ok else t["wrong"]} '
                 f'({t["added"]}: {t["noise"][sm["truth"]]})</div>')
    notes = []
    if sm["resized"]:
        (h, w), (h2, w2) = sm["original"], sm["shape"][:2]
        notes.append(t["resized"].format(w=w, h=h, w2=w2, h2=h2, device=DEVICE_NAME))
    if len(sm["shape"]) == 3:
        notes.append(t["colour"])
    method = t["methods"].get(sm["method"], t["unchanged"])
    if not sm["auto"]:
        headline = t["found_manual"].format(method=method)
    elif sm["method"] is None:
        headline = t["found_none"]
    else:
        short = re.sub(r" \([^()]*\)$", "", level)  # drop the trailing note, e.g. "(0-255 scale)"
        headline = t["found"].format(noise=t["noise"][noise], level=short, method=method)
    spectrum = (f'<div class="spec"><div class="k">{t["spectrum"]}</div>'
                f'<img src="data:image/png;base64,{sm["spectrum"]}"></div>') if sm.get("spectrum") else ""
    return (f'<div class="result-card"><p class="summary">{headline}</p>'
            f'<div class="rc-top"><div class="rc-label">{t["detected"]}</div>'
            f'<span class="badge b-{noise}">{t["noise"][noise]}</span><span class="muted">{level}</span></div>'
            f'<div class="result-grid"><div><div class="k">{t["chosen"] if sm["auto"] else t["chosen_manual"]}</div>'
            f'<div class="v">{method}</div></div><div><div class="k">{t["time"]}</div>'
            f'<div class="v">{num(sm["seconds"], 2, lang)} {t["sec"]} · {DEVICE_NAME}</div></div></div>{truth}'
            f'<p class="why">{why}</p>' + spectrum + "".join(f'<p class="note">{n}</p>' for n in notes) + "</div>")


def evidence(sm, lang):
    e, f, pr = TEXT[lang]["evidence"], sm["features"], TEXT[lang]["periodic_row"]
    return "\n".join([
        e[0], "|---|---|---|",
        f"| {e[1]} | {num(f['purity'], 2, lang)} | {e[2].format(p=num(SP_PURITY, 3, lang))} |",
        f"| {e[3]} | {pct(num(f['impulses'] * 100, 2, lang), lang)} | {e[4].format(s=num(SP_MIN_SHARE * 100, 1, lang))} |",
        f"| {e[5]} | {num(f['floor'], 1, lang)} | {e[6].format(f=f'{NOISE_FLOOR:g}')} |",
        f"| {e[7]} | {num(f['slope'], 2, lang)} | {e[8].format(sl=num(SPECKLE_SLOPE, 3, lang))} |",
        f"| {pr[0]} | {num(f['periodic'], 2, lang)} / {num(f['stripe_amp'] * 255, 1, lang)} | "
        f"{pr[1].format(p=num(PEAK_MIN, 1, lang), a=num(AMP_MIN * 255, 1, lang))} |",
        "", e[9]])


def metrics_md(m, lang):
    noisy, cleaned = TEXT[lang]["metrics"]
    return "\n".join(["| | PSNR (dB) | SSIM |", "|---|---|---|",
                      f"| {noisy} | {num(m[0], 2, lang)} | {num(m[1], 3, lang)} |",
                      f"| {cleaned} | **{num(m[2], 2, lang)}** | **{num(m[3], 3, lang)}** |"])


def table_df(rows, chosen, lang):
    t = TEXT[lang]
    df = pd.DataFrame([(t["methods"][m] + (t["mark"] if m == chosen else ""), num(p, 2, lang), num(s, 3, lang), ms)
                       for m, p, s, ms in rows], columns=t["columns"][1:])
    df.insert(0, t["columns"][0], range(1, len(df) + 1))
    return df


def video_html(s, lang):
    t = TEXT[lang]
    stats = [f"{num(s['duration'], 1, lang)} {t['sec']}", f"{s['frames']}",
             f"{s['noisy_frames']} ({pct(num(100 * s['noisy_frames'] / s['frames'], 0, lang), lang)})",
             f"{num(s['seconds'], 1, lang)} {t['sec']}"]
    boxes = "".join(f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div></div>'
                    for k, v in zip(t["stats"], stats))
    def bar(segments):
        return '<div class="tl">' + "".join(
            f'<div class="seg b-{g["noise"]}" style="flex: {g["frames"]}" '
            f'title="{num(g["start"], 1, lang)}–{num(g["end"], 1, lang)} {t["sec"]}"></div>' for g in segments) + "</div>"

    half, full = num(s["duration"] / 2, 1, lang), num(s["duration"], 1, lang)
    items = "".join(
        f'<li><span class="dot b-{g["noise"]}"></span><b>{num(g["start"], 1, lang)}–{num(g["end"], 1, lang)} '
        f'{t["sec"]}</b>{t["noise"][g["noise"]]}'
        + (f' → {t["methods"][g["method"]]}' if g["method"] else "") + "</li>" for g in s["segments"])
    test, timeline = s.get("test"), bar(s["segments"])
    if test:  # known noise was added: show the added part above the detected one
        timeline = "".join(f'<div class="tlrow"><span class="tll">{label}</span>{bar(segs)}</div>'
                           for label, segs in zip(t["vt_rows"], (test["segments"], s["segments"])))
    axis = (f'<div class="tl-axis{" indent" if test else ""}"><span>0 {t["sec"]}</span><span>{half} {t["sec"]}</span>'
            f'<span>{full} {t["sec"]}</span></div>')
    test_html = ""
    if test:
        added = t["vt_added"].format(noise=noise_label(test["noise"], test["level"], lang),
                                     a=num(test["start"], 1, lang), b=num(test["end"], 1, lang))
        values = [pct(num(100 * test["correct"], 1, lang), lang)] + [
            f"{num(v, 1, lang)} dB" if v is not None else "–" for v in (test["psnr_noisy"], test["psnr_clean"])]
        test_html = (f'<div class="test-head"><b>{t["vt_title"]}</b>: {added}</div><div class="stats stats3">'
                     + "".join(f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div></div>'
                               for k, v in zip(t["vt_stats"], values)) + "</div>")
    return (f'<div class="vcard"><div class="stats">{boxes}</div><div class="k">{t["timeline"]}</div>'
            f'{timeline}{axis}<ul class="seglist">{items}</ul>{test_html}</div>')


def placeholder(key, lang):
    return f'<p class="placeholder">{TEXT[lang][key]}</p>'


def clean_photo(path, method, lang):
    if path is None:
        return placeholder("placeholder", lang), None, gr.DownloadButton(visible=False), "", None
    img = load(path)
    try:
        r = run(img, method)
    except ValueError as e:
        raise gr.Error(TEXT[lang]["error"].format(e=e))
    sm = summary(r, img.shape, auto=method == "auto")
    return (card(sm, lang), (to_u8(r["input"]), to_u8(r["output"])),
            gr.DownloadButton(value=save_png(r["output"], "clean_"), visible=True), evidence(sm, lang), sm)


def run_video(path, test, lang, progress):
    t = TEXT[lang]
    try:
        return process_video(path, WORK_DIR, labels=t["overlay"], test=test,
                             progress=lambda p: progress(p, desc=t["working"]))
    except ValueError as e:
        raise gr.Error(t["error"].format(e=e))


def clean_video(path, lang, progress=gr.Progress()):
    if path is None:
        raise gr.Error(TEXT[lang]["need_video"])
    clean, compare, s = run_video(path, None, lang, progress)
    return video_html(s, lang), str(compare), gr.DownloadButton(value=str(clean), visible=True), s


def test_video(path, noise_key, start_pct, end_pct, lang, progress=gr.Progress()):
    """Known noise in a chosen part of a clean video, then the normal video pipeline."""
    t = TEXT[lang]
    if path is None:
        raise gr.Error(t["need_clean_video"])
    if end_pct <= start_pct:
        raise gr.Error(t["vt_order"])
    noise_type, level = noise_key.split("|")
    test = dict(noise=noise_type, level=float(level), start=start_pct / 100, end=end_pct / 100)
    clean, compare, s = run_video(path, test, lang, progress)
    return (video_html(s, lang), str(compare), gr.DownloadButton(value=s["test"]["noisy_file"], visible=True),
            gr.DownloadButton(value=str(clean), visible=True), s)


def test_photo(path, noise_key, compare, lang):
    if path is None:
        raise gr.Error(TEXT[lang]["need_clean"])
    noise_type, level = noise_key.split("|")
    level = float(level)
    clean = shrink(load(path))  # same size for the clean, noisy and denoised image
    seed = make_seed("dashboard", noise_type, level)
    noisy = quantize(add_periodic(clean, level, seed) if noise_type == "periodic" else
                     add_noise(clean, noise_type, level, seed))
    r = run(noisy)
    sm = summary(r, noisy.shape, truth=noise_type)
    m = (psnr(clean, noisy), ssim(clean, noisy), psnr(clean, r["output"]), ssim(clean, r["output"]))
    rows = None
    if compare:
        rows = []
        for name in ALL_METHODS:
            out, ms = timed(apply_method, noisy, name)
            rows.append((name, psnr(clean, out), ssim(clean, out), round(ms)))
        rows.sort(key=lambda row: -row[1])
    table = gr.Dataframe(value=table_df(rows, r["method"], lang), visible=True) if rows else gr.Dataframe(visible=False)
    state = dict(summary=sm, metrics=m, rows=rows)
    return (save_png(noisy, "noisy_"), card(sm, lang), (to_u8(noisy), to_u8(r["output"])), metrics_md(m, lang), table,
            state)


def make_examples():
    """Sample photos made from images that ship with scikit-image, and a 10 s demo video."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    clean = {"camera": skimage.data.camera(), "astronaut": skimage.data.astronaut(),
             "coffee": skimage.data.coffee(), "cat": skimage.data.chelsea(), "moon": skimage.data.moon(),
             "coins": skimage.data.coins(), "tissue": skimage.data.immunohistochemistry(),
             "rocket": skimage.data.rocket()}
    noisy = [("camera", "gaussian", 25, "camera_gaussian25"), ("coffee", "sp", 0.10, "coffee_saltpepper10"),
             ("cat", "speckle", 0.05, "cat_speckle005"), ("astronaut", "gaussian", 15, "astronaut_gaussian15"),
             ("camera", "sp", 0.05, "camera_saltpepper5"), ("cat", None, 0, "cat_clean"),
             ("moon", "gaussian", 35, "moon_gaussian35"), ("coins", "sp", 0.20, "coins_saltpepper20"),
             ("tissue", "speckle", 0.10, "tissue_speckle010"), ("rocket", "gaussian", 50, "rocket_gaussian50"),
             ("astronaut", "periodic", 0.20, "astronaut_periodic020"), ("camera", "periodic", 0.10, "camera_periodic010")]
    examples_noisy = []
    for name, noise_type, level, file in noisy:
        img = to_float(clean[name])
        if noise_type == "periodic":
            img = add_periodic(img, level, make_seed(name, noise_type, level))
        elif noise_type:
            img = add_noise(img, noise_type, level, make_seed(name, noise_type, level))
        Image.fromarray(to_u8(img)).save(WORK_DIR / f"{file}.png")
        examples_noisy.append([str(WORK_DIR / f"{file}.png")])
    examples_clean = []
    for name, img in clean.items():
        Image.fromarray(img).save(WORK_DIR / f"{name}_clean.png")
        examples_clean.append([str(WORK_DIR / f"{name}_clean.png")])
    # Real camera footage (Xiph.org test sequences): the tennis clip with salt & pepper from 1.0 to 8.5 s for the
    # Video tab, and the clean "foreman" and tennis clips for the video test tab.
    demo = WORK_DIR / "tennis_saltpepper.mp4"
    if not demo.exists():
        make_demo_video(demo)
    clean_videos = []
    for name, file in (("foreman", "foreman_clean.mp4"), ("stefan", "tennis_clean.mp4")):
        if not (WORK_DIR / file).exists():
            shutil.copyfile(ASSETS / f"{name}.mp4", WORK_DIR / file)
        clean_videos.append([str(WORK_DIR / file)])
    return examples_noisy, examples_clean, [[str(demo)]], clean_videos


def build():
    examples_noisy, examples_clean, examples_video, examples_vclean = make_examples()
    t = TEXT[DEFAULT_LANG]
    with gr.Blocks(title="Noise-Type-Aware Image Denoising") as demo:
        last1, last2, last_v, last_vt = gr.State(None), gr.State(None), gr.State(None), gr.State(None)
        with gr.Row(equal_height=False):
            head = gr.HTML(header(DEFAULT_LANG))
            lang = gr.Radio([("English", "en"), ("Türkçe", "tr")], value=DEFAULT_LANG, label="Language / Dil",
                            scale=0, min_width=220)

        with gr.Tab(t["tab1"]) as tab1:
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    photo = gr.Image(label=t["noisy_photo"], type="filepath", image_mode=None, format="png",
                                     sources=["upload", "clipboard"], height=340)
                    method = gr.Dropdown(method_choices(DEFAULT_LANG), value="auto", label=t["method"],
                                         info=t["method_info"])
                    gr.Examples(examples_noisy, inputs=photo, label="Examples / Örnekler", examples_per_page=12)
                with gr.Column(scale=7):
                    result = gr.HTML(placeholder("placeholder", DEFAULT_LANG))
                    slider = gr.ImageSlider(label=t["slider"], type="numpy", format="png", height=420,
                                            interactive=False)
                    download = gr.DownloadButton(t["download"], visible=False)
                    with gr.Accordion(t["why_box"], open=False) as why_box:
                        proof = gr.Markdown()
            outputs = [result, slider, download, proof, last1]
            photo.change(clean_photo, [photo, method, lang], outputs)
            method.change(clean_photo, [photo, method, lang], outputs)

        with gr.Tab(t["tab_video"]) as tab_v:
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    video_in = gr.Video(label=t["noisy_video"], sources=["upload"], height=300)
                    run_video = gr.Button(t["run_video"], variant="primary", size="lg")
                    video_info = gr.Markdown(t["video_info"])
                    gr.Examples(examples_video, inputs=video_in, label="Example / Örnek")
                with gr.Column(scale=7):
                    video_card = gr.HTML(placeholder("video_placeholder", DEFAULT_LANG))
                    video_out = gr.Video(label=t["video_result"], autoplay=True, loop=True, interactive=False,
                                         height=330)
                    video_download = gr.DownloadButton(t["download_video"], visible=False)
            run_video.click(clean_video, [video_in, lang], [video_card, video_out, video_download, last_v])

        with gr.Tab(t["tab2"]) as tab2:
            test_intro = gr.Markdown(t["test_intro"])
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    clean_in = gr.Image(label=t["clean_photo"], type="filepath", image_mode=None, format="png",
                                        sources=["upload", "clipboard"], height=300)
                    noise_in = gr.Dropdown(noise_choices(DEFAULT_LANG), value="gaussian|25", label=t["noise_to_add"])
                    compare = gr.Checkbox(label=t["compare"])
                    run_test = gr.Button(t["run_test"], variant="primary")
                    gr.Examples(examples_clean, inputs=clean_in, label="Examples / Örnekler")
                with gr.Column(scale=7):
                    test_card = gr.HTML()
                    test_slider = gr.ImageSlider(label=t["test_slider"], type="numpy", format="png", height=380,
                                                 interactive=False)
                    test_metrics = gr.Markdown()
                    test_table = gr.Dataframe(visible=False, interactive=False, label=t["table"])
                    noisy_file = gr.File(label=t["noisy_file"])
            run_test.click(test_photo, [clean_in, noise_in, compare, lang],
                           [noisy_file, test_card, test_slider, test_metrics, test_table, last2])

        with gr.Tab(t["tab_vtest"]) as tab_vt:
            vt_intro = gr.Markdown(t["vt_intro"])
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    vt_in = gr.Video(label=t["clean_video"], sources=["upload"], height=280)
                    vt_noise = gr.Dropdown(noise_choices(DEFAULT_LANG), value="sp|0.1", label=t["vt_noise"])
                    with gr.Row():
                        vt_from = gr.Slider(0, 100, value=20, step=5, label=t["vt_from"])
                        vt_to = gr.Slider(0, 100, value=80, step=5, label=t["vt_to"])
                    vt_run = gr.Button(t["run_vtest"], variant="primary", size="lg")
                    vt_info = gr.Markdown(t["vt_info"])
                    gr.Examples(examples_vclean, inputs=vt_in, label="Examples / Örnekler")
                with gr.Column(scale=7):
                    vt_card = gr.HTML(placeholder("vt_placeholder", DEFAULT_LANG))
                    vt_out = gr.Video(label=t["video_result"], autoplay=True, loop=True, interactive=False, height=330)
                    vt_noisy_dl = gr.DownloadButton(t["download_noisy_video"], visible=False)
                    vt_clean_dl = gr.DownloadButton(t["download_video"], visible=False)
            vt_run.click(test_video, [vt_in, vt_noise, vt_from, vt_to, lang],
                         [vt_card, vt_out, vt_noisy_dl, vt_clean_dl, last_vt])

        footer = gr.Markdown(t["footer"].format(device=DEVICE_NAME))

        def switch(lg, method_value, noise_value, vt_value, s1, s2, sv, svt):
            t = TEXT[lg]
            card2, metrics2, table2 = "", "", gr.Dataframe(label=t["table"])
            if s2:
                card2, metrics2 = card(s2["summary"], lg), metrics_md(s2["metrics"], lg)
                if s2["rows"]:
                    table2 = gr.Dataframe(value=table_df(s2["rows"], s2["summary"]["method"], lg), label=t["table"])
            return (header(lg), gr.Tab(label=t["tab1"]), gr.Tab(label=t["tab_video"]), gr.Tab(label=t["tab2"]),
                    gr.Tab(label=t["tab_vtest"]),
                    gr.Image(label=t["noisy_photo"]),
                    gr.Dropdown(choices=method_choices(lg), value=method_value, label=t["method"], info=t["method_info"]),
                    card(s1, lg) if s1 else placeholder("placeholder", lg), gr.ImageSlider(label=t["slider"]),
                    gr.DownloadButton(label=t["download"]), gr.Accordion(label=t["why_box"]),
                    evidence(s1, lg) if s1 else "",
                    gr.Video(label=t["noisy_video"]), gr.Button(value=t["run_video"]), t["video_info"],
                    video_html(sv, lg) if sv else placeholder("video_placeholder", lg), gr.Video(label=t["video_result"]),
                    gr.DownloadButton(label=t["download_video"]),
                    t["vt_intro"], gr.Video(label=t["clean_video"]),
                    gr.Dropdown(choices=noise_choices(lg), value=vt_value, label=t["vt_noise"]),
                    gr.Slider(label=t["vt_from"]), gr.Slider(label=t["vt_to"]), gr.Button(value=t["run_vtest"]),
                    t["vt_info"], video_html(svt, lg) if svt else placeholder("vt_placeholder", lg),
                    gr.Video(label=t["video_result"]), gr.DownloadButton(label=t["download_noisy_video"]),
                    gr.DownloadButton(label=t["download_video"]),
                    t["test_intro"], gr.Image(label=t["clean_photo"]),
                    gr.Dropdown(choices=noise_choices(lg), value=noise_value, label=t["noise_to_add"]),
                    gr.Checkbox(label=t["compare"]), gr.Button(value=t["run_test"]), card2,
                    gr.ImageSlider(label=t["test_slider"]), metrics2, table2, gr.File(label=t["noisy_file"]),
                    t["footer"].format(device=DEVICE_NAME))

        lang.change(switch, [lang, method, noise_in, vt_noise, last1, last2, last_v, last_vt],
                    [head, tab1, tab_v, tab2, tab_vt, photo, method, result, slider, download, why_box, proof,
                     video_in, run_video, video_info, video_card, video_out, video_download,
                     vt_intro, vt_in, vt_noise, vt_from, vt_to, vt_run, vt_info, vt_card, vt_out, vt_noisy_dl,
                     vt_clean_dl,
                     test_intro, clean_in, noise_in, compare, run_test, test_card, test_slider, test_metrics, test_table,
                     noisy_file, footer])
    return demo


def launch(share=False, port=None, **kwargs):
    demo = build()
    demo.queue(default_concurrency_limit=1)
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate",
                           font=["-apple-system", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"])
    return demo.launch(share=share, server_port=port, theme=theme, css=CSS, allowed_paths=[str(WORK_DIR)], **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    launch(share=args.share, port=args.port)
