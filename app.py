# app.py
# Streamlit demo penelitian klasifikasi penyakit daun tomat + XAI
# Jalankan dari terminal: streamlit run app.py

import os
import json
import shutil
import tempfile
from pathlib import Path

import gdown

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from lime import lime_image
from skimage.segmentation import slic, find_boundaries


# ============================================================
# 1. KONFIGURASI APLIKASI DAN LOKASI FILE PENELITIAN
# ============================================================

st.set_page_config(
    page_title="Tomato Leaf",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Folder lokal opsional untuk file kecil seperti class_names.json dan CSV.
DEFAULT_PROJECT_DIR = os.environ.get(
    "TOMAT_PROJECT_DIR",
    str(Path(__file__).resolve().parent / "Tomat_SCP_Final")
)

# Folder checkpoint Google Drive (Anyone with the link - Viewer).
CHECKPOINT_FOLDER_URL = os.environ.get(
    "TOMAT_CHECKPOINT_FOLDER_URL",
    "https://drive.google.com/drive/folders/1Ow0A8Er_DppYPmulK2VC562dCYzNfF8D"
)
CHECKPOINT_CACHE_DIR = Path(tempfile.gettempdir()) / "tomat_checkpoints"

FALLBACK_CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

IMG_SIZE = 224
LIME_SAMPLES = 1000       # mengikuti konfigurasi eksperimen utama
LIME_SEGMENTS = 50
LIME_SEED = 1             # seed utama LIME pada eksperimen
LIME_BATCH_SIZE = 32

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SELECTED_MODEL = "Model-Scale"  # Skor komposit tertinggi pada sintesis akhir (0,7667).

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_project_paths(project_dir: str):
    root = Path(project_dir).expanduser()
    return {
        "root": root,
        "baseline": root / "baseline",
        "augmentation": root / "augmentasi",
        "checkpoints": root / "checkpoints",
    }


# ============================================================
# 2. FUNGSI MODEL DAN PREPROCESSING
# ============================================================

def read_class_names(project_dir: str):
    paths = get_project_paths(project_dir)
    class_file = paths["baseline"] / "class_names.json"

    if class_file.exists():
        with open(class_file, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        # Urutan fallback mengikuti pemetaan 10 kelas penelitian.
        class_names = FALLBACK_CLASS_NAMES.copy()

    if len(class_names) != 10:
        raise ValueError(
            f"Jumlah kelas adalah {len(class_names)}, "
            "sedangkan model penelitian menggunakan 10 kelas."
        )
    return class_names


def checkpoint_path(
    project_dir: str,
    model_name: str,
    checkpoint_dir: str | Path | None = None
) -> Path:
    paths = get_project_paths(project_dir)
    root = Path(checkpoint_dir) if checkpoint_dir else paths["checkpoints"]
    if model_name == "Model-0":
        return root / "model0_noaug.pt"
    return root / model_name / "best.pt"


def required_checkpoint_paths(checkpoint_dir: str | Path):
    # Aplikasi hanya menggunakan model terpilih berdasarkan skor komposit akhir.
    root = Path(checkpoint_dir)
    return [root / SELECTED_MODEL / "best.pt"]


def local_checkpoint_dir(project_dir: str):
    candidate = get_project_paths(project_dir)["checkpoints"]
    if all(path.exists() for path in required_checkpoint_paths(candidate)):
        return candidate
    return None


@st.cache_resource(show_spinner=False)
def download_checkpoint_folder(folder_url: str, target_dir: str) -> str:
    target = Path(target_dir)
    required = required_checkpoint_paths(target)

    if all(path.exists() for path in required):
        return str(target)

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    try:
        gdown.download_folder(
            url=folder_url,
            output=str(target),
            quiet=True,
            use_cookies=False,
            remaining_ok=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint gagal diunduh dari Google Drive. Pastikan folder "
            "dapat diakses oleh Anyone with the link (Viewer). "
            f"Detail: {exc}"
        ) from exc

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Struktur folder checkpoint tidak sesuai. File yang belum "
            "ditemukan: " + ", ".join(missing)
        )

    return str(target)


def get_checkpoint_dir(project_dir: str) -> Path:
    local_dir = local_checkpoint_dir(project_dir)
    if local_dir is not None:
        return local_dir

    return Path(download_checkpoint_folder(
        CHECKPOINT_FOLDER_URL,
        str(CHECKPOINT_CACHE_DIR),
    ))


def make_model(num_classes: int):
    # Arsitektur mengikuti notebook penelitian:
    # EfficientNet-B0 dengan classifier akhir untuk 10 kelas.
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )
    return model


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state", "model_state", "model_state_dict", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        # Jika checkpoint langsung berupa state_dict
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint

    raise ValueError(
        "Format checkpoint tidak dikenali. "
        "Bobot model tidak ditemukan pada checkpoint."
    )


@st.cache_resource(show_spinner="Memuat model EfficientNet-B0...")
def load_model_cached(
    model_name: str,
    project_dir: str,
    checkpoint_dir: str,
    checkpoint_mtime: float
):
    del checkpoint_mtime  # menjadi bagian cache key agar cache berubah jika file berubah
    class_names = read_class_names(project_dir)
    path = checkpoint_path(project_dir, model_name, checkpoint_dir)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint untuk {model_name} tidak ditemukan:\n{path}"
        )

    try:
        checkpoint = torch.load(
            path, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        # Kompatibilitas dengan versi PyTorch yang belum memiliki weights_only
        checkpoint = torch.load(path, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        saved_classes = checkpoint.get(
            "classes", checkpoint.get("class_names")
        )
        if saved_classes is not None and list(saved_classes) != class_names:
            raise ValueError(
                "Urutan kelas pada checkpoint tidak sama dengan class_names.json."
            )

    state_dict = extract_state_dict(checkpoint)
    # Menghapus prefix DataParallel bila ada.
    state_dict = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }

    model = make_model(len(class_names))
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


def preprocess_image(image: Image.Image):
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    image_float = np.asarray(image, dtype=np.float32) / 255.0
    normalized = (image_float - MEAN) / STD
    tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1)
    ).unsqueeze(0).float().to(DEVICE)
    return image_float, tensor


def predict_image(model, tensor):
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

    predicted_index = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_index])
    return predicted_index, confidence, probabilities


def predict_lime_batch(model, images):
    """Prediksi batch untuk LIME; input berupa array RGB [0, 1]."""
    outputs = []

    for start in range(0, len(images), LIME_BATCH_SIZE):
        batch = np.asarray(
            images[start:start + LIME_BATCH_SIZE],
            dtype=np.float32
        )
        normalized = (batch - MEAN) / STD
        tensor = torch.from_numpy(
            normalized.transpose(0, 3, 1, 2)
        ).float().to(DEVICE)

        with torch.no_grad():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)

        outputs.append(probabilities.cpu().numpy())

    return np.concatenate(outputs, axis=0)


# ============================================================
# 3. EXPLAINABLE AI: GRAD-CAM DAN LIME
# ============================================================

def create_gradcam(model, image_float, target_class):
    normalized = (image_float - MEAN) / STD
    input_tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1)
    ).unsqueeze(0).float().to(DEVICE)

    with GradCAM(
        model=model,
        target_layers=[model.features[-1]]
    ) as cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(target_class)]
        )[0]

    grayscale_cam = (
        grayscale_cam - grayscale_cam.min()
    ) / (grayscale_cam.max() - grayscale_cam.min() + 1e-8)

    overlay = show_cam_on_image(
        image_float.astype(np.float32),
        grayscale_cam,
        use_rgb=True
    )
    return overlay, grayscale_cam


def create_lime(model, image_float, target_class):
    explainer = lime_image.LimeImageExplainer(random_state=LIME_SEED)

    segmentation_fn = lambda image: slic(
        image,
        n_segments=LIME_SEGMENTS,
        compactness=10,
        sigma=1,
        start_label=0
    )

    explanation = explainer.explain_instance(
        image_float.astype(np.double),
        classifier_fn=lambda images: predict_lime_batch(model, images),
        labels=(target_class,),
        top_labels=None,
        hide_color=0,
        num_samples=LIME_SAMPLES,
        segmentation_fn=segmentation_fn,
        random_seed=LIME_SEED,
        batch_size=LIME_BATCH_SIZE
    )

    heatmap = np.zeros(explanation.segments.shape, dtype=np.float32)
    for segment_id, weight in explanation.local_exp[target_class]:
        heatmap[explanation.segments == segment_id] = abs(float(weight))

    heatmap = (
        heatmap - heatmap.min()
    ) / (heatmap.max() - heatmap.min() + 1e-8)

    # Visualisasi mengikuti fungsi lime_visual pada notebook penelitian.
    mask = heatmap >= 0.5
    lime_overlay = image_float.copy()

    if np.any(heatmap > 0):
        lime_overlay[mask] = (
            0.55 * lime_overlay[mask]
            + 0.45 * np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        lime_overlay[
            find_boundaries(mask, mode="inner")
        ] = [1.0, 1.0, 0.0]

    return np.clip(lime_overlay, 0.0, 1.0), heatmap


# ============================================================
# 4. KOMPONEN TAMPILAN
# ============================================================

def display_class_name(class_name: str) -> str:
    return (
        class_name
        .replace("Tomato___", "")
        .replace("_", " ")
        .replace("  ", " ")
        .strip()
        .title()
    )


def render_prediction_demo(project_dir: str, class_names):
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">TOMATO LEAF</div>
            <h1>Tomato Leaf Disease<br>Classification &amp; Explainable AI</h1>
            <p>
                Klasifikasi penyakit daun tomat menggunakan EfficientNet-B0
                dengan visualisasi penjelasan Grad-CAM dan LIME.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Klasifikasi Penyakit Daun Tomat")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(
            """
            EfficientNet-B0 digunakan untuk mengklasifikasikan penyakit
            daun tomat ke dalam 10 kategori. Grad-CAM dan LIME menampilkan
            visualisasi bagian citra yang berpengaruh terhadap hasil
            prediksi model.
            """
        )
    with right:
        st.info(
            "**Informasi Klasifikasi**\n\n"
            "Unggah citra daun tomat untuk memperoleh hasil prediksi, "
            "tingkat kepercayaan model, serta visualisasi penjelasan "
            "menggunakan Grad-CAM dan LIME."
        )

    st.markdown("---")
    st.caption(
        "Model yang digunakan: **EfficientNet-B0 – Model-Scale**. "
        "Model ini memperoleh skor komposit tertinggi (0,7667) "
        "pada sintesis multi-kriteria penelitian."
    )
    uploaded_file = st.file_uploader(
        "Unggah gambar daun tomat",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False
    )

    if uploaded_file is None:
        st.markdown(
            """
            <div class="upload-hint">
                <h3>Unggah Citra Daun Tomat</h3>
                <p>Pilih gambar berformat JPG, JPEG, atau PNG untuk melihat hasil klasifikasi.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    try:
        with st.spinner("Menyiapkan model klasifikasi..."):
            checkpoint_dir = get_checkpoint_dir(project_dir)
        ckpt = checkpoint_path(project_dir, SELECTED_MODEL, checkpoint_dir)

        image = Image.open(uploaded_file).convert("RGB")
        image_float, input_tensor = preprocess_image(image)

        model = load_model_cached(
            SELECTED_MODEL,
            str(get_project_paths(project_dir)["root"]),
            str(checkpoint_dir),
            ckpt.stat().st_mtime
        )

        with st.spinner("Melakukan klasifikasi citra..."):
            pred_idx, confidence, probabilities = predict_image(model, input_tensor)

        st.markdown("---")
        st.subheader("Hasil Klasifikasi")
        result_col, image_col = st.columns([1, 1.2])

        with result_col:
            st.markdown("**Prediksi model**")
            st.success(display_class_name(class_names[pred_idx]))
            st.metric("Tingkat Kepercayaan", f"{confidence:.2%}")
            st.caption("Model: EfficientNet-B0 – Model-Scale")

            top_indices = np.argsort(probabilities)[::-1][:5]
            top_df = pd.DataFrame({
                "Kelas": [display_class_name(class_names[i]) for i in top_indices],
                "Probabilitas": [float(probabilities[i]) for i in top_indices],
            })
            st.markdown("**Lima probabilitas tertinggi**")
            st.dataframe(
                top_df.style.format({"Probabilitas": "{:.2%}"}),
                use_container_width=True,
                hide_index=True
            )

        with image_col:
            st.image(
                image_float,
                caption="Citra masukan (224 × 224 piksel)",
                use_container_width=True
            )

        st.markdown("---")
        st.subheader("Visualisasi Penjelasan Model")
        st.caption(
            "Grad-CAM dan LIME menjelaskan kelas hasil prediksi yang sama. "
            "LIME menggunakan 1.000 sampel perturbasi sesuai konfigurasi penelitian."
        )

        with st.spinner("Menghasilkan visualisasi Grad-CAM dan LIME..."):
            gradcam_overlay, _ = create_gradcam(model, image_float, pred_idx)
            lime_overlay, _ = create_lime(model, image_float, pred_idx)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(image_float, caption="Citra Asli", use_container_width=True)
        with c2:
            st.image(gradcam_overlay, caption="Grad-CAM", use_container_width=True)
        with c3:
            st.image(lime_overlay, caption="LIME", use_container_width=True)

        st.info(
            "Visualisasi Grad-CAM dan LIME menunjukkan bagian citra yang "
            "berkontribusi terhadap prediksi model, bukan segmentasi "
            "ground-truth penyakit."
        )

    except Exception as exc:
        st.error("Terjadi kendala saat memproses citra.")
        st.exception(exc)


# ============================================================
# 5. STYLE DAN HALAMAN UTAMA
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none;
    }
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #102b24 0%, #1f5944 58%, #38785a 100%);
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero .eyebrow {
        color: #b8e6c9;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .15em;
        margin-bottom: .7rem;
    }
    .hero h1 {
        color: white;
        font-size: clamp(2rem, 4vw, 3.2rem);
        line-height: 1.12;
        margin: 0 0 1rem 0;
    }
    .hero p {
        color: #e2f2e8;
        max-width: 760px;
        font-size: 1.05rem;
        margin-bottom: 0;
    }
    .upload-hint {
        border: 1px dashed #6a9d7d;
        border-radius: 14px;
        padding: 1.3rem;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Aplikasi hanya memiliki satu halaman: Tomato Leaf.
project_dir = DEFAULT_PROJECT_DIR

try:
    class_names = read_class_names(project_dir)
    render_prediction_demo(project_dir, class_names)

except Exception as error:
    st.error("Aplikasi belum dapat memuat model atau berkas pendukung.")
    st.code(str(error))
    st.markdown(
        """
        **Pastikan folder checkpoint Google Drive memuat file model terpilih:**
        ```text
        checkpoints/
        └── Model-Scale/
            └── best.pt
        ```
        Folder harus dapat diakses dengan izin **Anyone with the link – Viewer**.
        """
    )
