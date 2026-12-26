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
import matplotlib.pyplot as plt

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from lime import lime_image
from skimage.segmentation import slic, find_boundaries


# ============================================================
# 1. KONFIGURASI APLIKASI DAN LOKASI FILE PENELITIAN
# ============================================================

st.set_page_config(
    page_title="Tomato Leaf XAI | Research Demo",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded",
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

MODEL_OPTIONS = [
    "Model-0",
    "Model-Rotation",
    "Model-Flip",
    "Model-Translation",
    "Model-Shear",
    "Model-Scale",
    "Model-Brightness",
    "Model-Contrast",
]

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
    root = Path(checkpoint_dir)
    return [
        root / "model0_noaug.pt",
        *[root / name / "best.pt" for name in MODEL_OPTIONS[1:]],
    ]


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


def render_home():
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">RESEARCH DEMONSTRATION</div>
            <h1>Tomato Leaf Disease<br>Classification & Explainable AI</h1>
            <p>
                Demonstrasi penelitian klasifikasi penyakit daun tomat
                menggunakan EfficientNet-B0 serta visualisasi penjelasan
                Grad-CAM dan LIME.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", "18.160", "citra")
    c2.metric("Kelas", "10", "kategori")
    c3.metric("Skenario", "8", "baseline + 7 augmentasi")
    c4.metric("Sampel XAI", "50", "5 citra per kelas")

    st.markdown("### Tentang demonstrasi")
    left, right = st.columns([1.2, 1])

    with left:
        st.markdown(
            """
            Penelitian ini mengevaluasi pengaruh tujuh skenario augmentasi
            data terhadap kinerja klasifikasi dan kestabilan penjelasan
            model. EfficientNet-B0 digunakan sebagai model klasifikasi,
            sedangkan Grad-CAM dan LIME digunakan untuk menghasilkan
            visualisasi penjelasan.

            Aplikasi ini menyediakan dua bagian utama:
            - **Ringkasan penelitian:** rancangan eksperimen dan temuan utama.
            - **Demo klasifikasi & XAI:** unggah citra daun tomat untuk
              melihat prediksi model beserta visualisasi penjelasannya.
            """
        )

    with right:
        st.info(
            "**Catatan ruang lingkup**\n\n"
            "Aplikasi ini merupakan media demonstrasi hasil penelitian, "
            "bukan sistem diagnosis lapangan yang telah divalidasi untuk "
            "penggunaan pertanian secara langsung."
        )


def render_research_summary(project_dir: str):
    st.title("Ringkasan Penelitian")
    st.caption(
        "Ikhtisar metode, konfigurasi eksperimen, dan temuan utama penelitian."
    )

    st.markdown("### Rancangan eksperimen")
    st.markdown(
        """
        | Komponen | Pengaturan |
        |---|---|
        | Dataset | PlantVillage, citra berwarna daun tomat |
        | Jumlah kelas | 10 |
        | Pembagian data | Stratified 70% / 15% / 15% |
        | Citra pengujian klasifikasi | 2.724 |
        | Sampel evaluasi XAI | 50 (5 per kelas) |
        | Arsitektur | EfficientNet-B0 pretrained ImageNet |
        | Input | 224 × 224 piksel |
        | Optimizer | AdamW |
        | Learning rate | 0,0001 |
        | Batch size | 32 |
        | Epoch | 10 |
        """
    )

    st.markdown("### Skenario augmentasi")
    aug_data = pd.DataFrame({
        "Skenario": [
            "Model-0 (baseline)", "Rotation", "Flip", "Translation",
            "Shear", "Scale", "Brightness", "Contrast"
        ],
        "Pengaturan": [
            "Tanpa augmentasi",
            "Rotasi hingga 30°",
            "Horizontal flip, p = 0,5",
            "Pergeseran hingga 15% pada x dan y",
            "Shear 15°",
            "Skala 0,8–1,2",
            "Brightness 0,4",
            "Contrast 0,4",
        ]
    })
    st.dataframe(aug_data, use_container_width=True, hide_index=True)

    st.markdown("### Temuan utama")
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy tertinggi", "99,71%", "Shear")
    m2.metric("Macro F1 tertinggi", "99,48%", "Rotation")
    m3.metric("Skor komposit tertinggi", "0,7667", "Scale")

    st.markdown(
        """
        **Interpretasi hasil:** Shear menghasilkan accuracy tertinggi,
        sedangkan Rotation menghasilkan macro F1 tertinggi. Pada sintesis
        multi-kriteria dengan bobot utama yang digunakan, Scale memperoleh
        skor komposit tertinggi. Temuan ini tidak berarti satu augmentasi
        menjadi yang terbaik untuk seluruh metrik atau seluruh konfigurasi
        bobot.
        """
    )

    st.markdown("### Metode evaluasi XAI")
    x1, x2 = st.columns(2)
    with x1:
        st.markdown(
            """
            **Konsistensi spasial**
            - Intersection over Union (IoU)
            - Dice coefficient
            - Korelasi Pearson
            - Korelasi Spearman
            """
        )
    with x2:
        st.markdown(
            """
            **Fidelitas kausal**
            - Deletion AUC: nilai lebih rendah menunjukkan penurunan
              keyakinan lebih cepat saat area penting dihapus.
            - Insertion AUC: nilai lebih tinggi menunjukkan pemulihan
              keyakinan lebih cepat saat area penting dimasukkan.
            """
        )

    # Tampilkan file ranking aktual jika tersedia di folder hasil penelitian.
    aug_dir = get_project_paths(project_dir)["augmentation"]
    candidate_files = [
        aug_dir / "ranking_strategi_RQ5.csv",
        aug_dir / "sintesis_pareto.csv",
    ]
    ranking_file = next((p for p in candidate_files if p.exists()), None)

    if ranking_file is not None:
        st.markdown("### Tabel sintesis hasil dari notebook")
        try:
            ranking_df = pd.read_csv(ranking_file)
            st.dataframe(ranking_df, use_container_width=True)
            st.caption(f"Sumber tabel: {ranking_file.name}")
        except Exception as exc:
            st.warning(f"Tabel ranking tidak dapat dibaca: {exc}")
    else:
        st.caption(
            "Tabel ranking lengkap dapat ditampilkan otomatis jika file "
            "ranking_strategi_RQ5.csv atau sintesis_pareto.csv tersedia "
            "di folder augmentasi."
        )


def render_prediction_demo(project_dir: str, class_names):
    st.title("Demo Klasifikasi dan Explainable AI")
    st.write(
        "Unggah satu citra daun tomat. Aplikasi akan menampilkan prediksi "
        "EfficientNet-B0, tingkat keyakinan, Grad-CAM, dan LIME."
    )

    col_select, col_upload = st.columns([1, 1.5])
    with col_select:
        selected_model = st.selectbox(
            "Pilih model",
            MODEL_OPTIONS,
            index=MODEL_OPTIONS.index("Model-Scale"),
            help=(
                "Model-Scale dipilih sebagai default karena memperoleh "
                "skor komposit tertinggi pada sintesis utama. "
                "Pilihan ini bukan klaim bahwa Scale terbaik pada semua metrik."
            )
        )

        st.caption(
            "Model default: Model-Scale. Anda dapat memilih baseline "
            "atau model dari skenario augmentasi lain untuk demonstrasi."
        )

    with col_upload:
        uploaded_file = st.file_uploader(
            "Unggah gambar daun tomat",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False
        )

    paths = get_project_paths(project_dir)
    ckpt = checkpoint_path(project_dir, selected_model)

    if not ckpt.exists():
        st.error(
            f"Checkpoint {selected_model} belum ditemukan.\n\n"
            f"Lokasi yang diperiksa: `{ckpt}`"
        )
        st.info(
            "Pastikan folder checkpoints dari proyek penelitian tersedia "
            "dan struktur foldernya tidak diubah."
        )
        return

    if uploaded_file is None:
        st.markdown(
            """
            <div class="upload-hint">
                <h3>Mulai demonstrasi</h3>
                <p>Pilih model, lalu unggah citra daun tomat dalam format JPG, JPEG, atau PNG.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    try:
        with st.spinner("Mengunduh/menyiapkan checkpoint dari Google Drive..."):
            checkpoint_dir = get_checkpoint_dir(project_dir)
        ckpt = checkpoint_path(project_dir, selected_model, checkpoint_dir)

        image = Image.open(uploaded_file).convert("RGB")
        image_float, input_tensor = preprocess_image(image)

        st.markdown("---")
        st.subheader("Hasil klasifikasi")

        checkpoint_mtime = ckpt.stat().st_mtime
        model = load_model_cached(
            selected_model,
            str(paths["root"]),
            str(checkpoint_dir),
            checkpoint_mtime
        )

        with st.spinner("Melakukan klasifikasi citra..."):
            pred_idx, confidence, probabilities = predict_image(
                model, input_tensor
            )

        result_col, image_col = st.columns([1, 1.2])

        with result_col:
            st.markdown("**Prediksi model**")
            st.success(display_class_name(class_names[pred_idx]))
            st.metric("Confidence", f"{confidence:.2%}")
            st.caption(f"Model yang digunakan: {selected_model}")

            top_indices = np.argsort(probabilities)[::-1][:5]
            top_df = pd.DataFrame({
                "Kelas": [
                    display_class_name(class_names[i]) for i in top_indices
                ],
                "Probabilitas": [
                    float(probabilities[i]) for i in top_indices
                ],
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
                caption="Citra input (diubah ukurannya menjadi 224 × 224)",
                use_container_width=True
            )

        st.markdown("---")
        st.subheader("Visualisasi penjelasan model")
        st.caption(
            "Kedua metode menjelaskan kelas hasil prediksi model yang sama. "
            "LIME menggunakan 1.000 sampel perturbasi sesuai konfigurasi "
            "utama eksperimen."
        )

        with st.spinner(
            "Menghasilkan Grad-CAM dan LIME. Proses LIME dapat memerlukan waktu..."
        ):
            gradcam_overlay, _ = create_gradcam(
                model, image_float, pred_idx
            )
            lime_overlay, _ = create_lime(
                model, image_float, pred_idx
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(
                image_float,
                caption="Citra asli",
                use_container_width=True
            )
        with c2:
            st.image(
                gradcam_overlay,
                caption="Grad-CAM",
                use_container_width=True
            )
        with c3:
            st.image(
                lime_overlay,
                caption="LIME",
                use_container_width=True
            )

        st.info(
            "Peta Grad-CAM dan LIME merupakan visualisasi penjelasan model, "
            "bukan segmentasi ground-truth penyakit. Hasil aplikasi ini "
            "ditujukan untuk demonstrasi penelitian."
        )

    except Exception as exc:
        st.exception(exc)


# ============================================================
# 5. STYLE DAN NAVIGASI LANDING PAGE
# ============================================================

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    .hero {
        padding: 2.2rem 2.4rem;
        border-radius: 20px;
        background: linear-gradient(120deg, #102b24 0%, #1f5944 58%, #38785a 100%);
        color: white;
        margin-bottom: 1.4rem;
    }
    .hero .eyebrow {
        color: #b8e6c9;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        margin-bottom: 0.7rem;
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

with st.sidebar:
    st.title("🍅 Tomato Leaf XAI")
    st.caption("Research demonstration")
    page = st.radio(
        "Navigasi",
        [
            "Beranda",
            "Ringkasan Penelitian",
            "Demo Klasifikasi & XAI",
        ],
        index=0
    )

    st.divider()
    project_dir = st.text_input(
        "Folder proyek penelitian",
        value=DEFAULT_PROJECT_DIR,
        help=(
            "Folder lokal opsional untuk class_names.json dan file ringkasan. "
            "Checkpoint diunduh otomatis dari Google Drive."
        )
    )
    st.caption(f"Perangkat: {DEVICE}")

try:
    class_names = read_class_names(project_dir)

    if page == "Beranda":
        render_home()
    elif page == "Ringkasan Penelitian":
        render_research_summary(project_dir)
    else:
        render_prediction_demo(project_dir, class_names)

except Exception as error:
    st.error("Aplikasi belum dapat membaca berkas proyek penelitian.")
    st.code(str(error))
    st.markdown(
        """
        **Pastikan folder checkpoint Google Drive memiliki struktur berikut:**
        ```text
        checkpoints/
        ├── model0_noaug.pt
        ├── Model-Rotation/best.pt
        ├── Model-Flip/best.pt
        ├── Model-Translation/best.pt
        ├── Model-Shear/best.pt
        ├── Model-Scale/best.pt
        ├── Model-Brightness/best.pt
        └── Model-Contrast/best.pt
        ```
        Folder harus dapat diakses dengan izin **Anyone with the link – Viewer**.
        """
    )
