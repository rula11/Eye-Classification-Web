from pathlib import Path
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import numpy as np
import hashlib

from methods.method2_inference import run_method2
from methods.method1_inference import run_method1
from methods.method3_inference import run_method3

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Eye Image Classification System",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(115deg, #10243b 0%, #1c4568 65%, #28789a 100%);
        color: white; margin-bottom: 1rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0; font-size: 2rem;}
    .hero p {color: #e4eef7; margin: 0;}
    .method-card {
        border: 1px solid rgba(120,140,160,.30); border-radius: 14px;
        padding: 1rem 1.1rem; min-height: 170px;
        background: rgba(120,140,160,.045);
    }
    .method-name {font-size: .78rem; letter-spacing: .08em; font-weight: 700; opacity: .72;}
    .method-title {font-size: 1.08rem; font-weight: 700; margin: .35rem 0;}
    .muted {opacity: .72; font-size: .9rem;}
    div[data-testid="stMetric"] {
        border: 1px solid rgba(120,140,160,.25);
        padding: .8rem; border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
st.sidebar.title("👁️ Eye Classification")
st.sidebar.caption("Thesis demonstration interface")
menu = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Classification", "Method 1", "Method 2", "Method 3", "Comparison", "About"],
)
st.sidebar.divider()
st.sidebar.caption("Research prototype • Local browser application")

# ---------- Shared session state ----------
if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None
if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None
if "method2_result" not in st.session_state:
    st.session_state.method2_result = None
if "method1_result" not in st.session_state:
    st.session_state.method1_result = None
if "method3_result" not in st.session_state:
    st.session_state.method3_result = None

def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )

def model_status(method_folder):
    folder = APP_DIR / "models" / method_folder
    files = [p.name for p in folder.glob("*") if p.is_file()]
    return sorted(
        name for name in files
        if not name.startswith("PLACE_MODEL_FILES_HERE")
    )

def method_info(number):
    data = {
        1: ("Conventional Feature Extraction + Machine Learning",
            "Preprocessing → feature extraction (PIR, MRL, RAP) → trained ML classifier."),
        2: ("U-Net Segmentation + Feature Extraction + Machine Learning",
            "U-Net segmentation → feature extraction (PIR, MRL, RAP) → trained ML classifier."),
        3: ("ResNet50 End-to-End",
            "Image preprocessing → trained ResNet50 → class probabilities/prediction."),
    }
    return data[number]

def show_method_card(number, short=False):
    title, desc = method_info(number)
    folder = f"method{number}"
    artifacts = model_status(folder)
    st.markdown('<div class="method-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="method-name">METHOD {number}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="method-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="muted">{desc}</div>', unsafe_allow_html=True)
    if artifacts:
        st.success(f"Artifact ditemukan: {', '.join(artifacts[:3])}")
    else:
        st.warning("Model belum dihubungkan")
    st.markdown('</div>', unsafe_allow_html=True)

def upload_panel():
    uploaded = st.file_uploader(
        "Pilih satu citra mata frontal",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        help="Gunakan citra yang sesuai dengan format dan karakteristik dataset penelitian.",
        key="eye_image_uploader"
    )

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image_hash = hashlib.sha256(image_bytes).hexdigest()

        if image_hash != st.session_state.get("uploaded_hash"):
            image = Image.open(uploaded).convert("RGB")
            st.session_state.uploaded_image = image
            st.session_state.uploaded_name = uploaded.name
            st.session_state.uploaded_hash = image_hash
            st.session_state.method2_result = None
            st.session_state.method1_result = None
            st.session_state.method3_result = None

    if st.session_state.uploaded_image is not None:
        left, right = st.columns([1.2, 1])
        with left:
            st.image(st.session_state.uploaded_image, caption=st.session_state.uploaded_name, use_container_width=True)
        with right:
            st.markdown("**Informasi citra**")
            st.write(f"Nama file: `{st.session_state.uploaded_name}`")
            st.write(f"Dimensi: `{st.session_state.uploaded_image.width} × {st.session_state.uploaded_image.height}` piksel")
            st.info("Citra tersimpan sementara pada sesi browser ini.")
        return True
    return False



# ============================================================
# VISUALISASI GABUNGAN METHOD 1 DAN METHOD 2
# ============================================================

def _prepare_panel_image(array, categorical=False):
    arr = np.asarray(array)

    if categorical:
        # 0 = background, 1 = sclera, 2 = iris, 3 = pupil
        palette = np.array([
            [20, 20, 20],
            [80, 180, 255],
            [255, 180, 0],
            [255, 70, 70],
        ], dtype=np.uint8)

        arr = np.clip(arr.astype(np.int32), 0, 3)
        arr = palette[arr]

    elif arr.ndim == 2:
        if arr.dtype == bool:
            arr = arr.astype(np.uint8) * 255
        else:
            arr = np.nan_to_num(arr)
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        arr = np.stack([arr] * 3, axis=-1)

    elif arr.ndim == 3:
        arr = np.nan_to_num(arr)
        arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.shape[2] == 4:
            arr = arr[:, :, :3]

    else:
        raise ValueError("Format citra visualisasi tidak dikenali.")

    return Image.fromarray(arr).convert("RGB")


def _make_contact_sheet(panels, columns=3,
                        tile_width=420, tile_height=280):

    rows = (len(panels) + columns - 1) // columns
    header_height = 36
    cell_height = tile_height + header_height

    canvas = Image.new(
        "RGB",
        (columns * tile_width, rows * cell_height),
        (25, 32, 43)
    )

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for index, (title, array, categorical) in enumerate(panels):

        image = _prepare_panel_image(
            array,
            categorical=categorical
        )

        image.thumbnail(
            (tile_width - 16, tile_height - 16),
            Image.Resampling.LANCZOS
        )

        col = index % columns
        row = index // columns

        x = col * tile_width
        y = row * cell_height

        draw.rectangle(
            [x, y, x + tile_width, y + header_height],
            fill=(35, 76, 105)
        )

        draw.text(
            (x + 10, y + 11),
            title,
            fill=(255, 255, 255),
            font=font
        )

        image_x = x + (tile_width - image.width) // 2
        image_y = y + header_height + (
            tile_height - image.height
        ) // 2

        canvas.paste(image, (image_x, image_y))

    return canvas


def create_method1_visualization(visualization):

    panels = [
        ("01 - Resize", visualization["resized"], False),
        ("02 - Morphological Reconstruction", visualization["reconstructed"], False),
        ("03 - Adaptive Threshold", visualization["adaptive"], False),
        ("04 - Pupil Mask", visualization["pupil_mask"], False),
        ("05 - Pupil Detection", visualization["pupil_detection"], False),
        ("06 - Iris and Pupil Detection", visualization["iris_pupil_detection"], False),
        ("07 - ROI Detection", visualization["roi_detection"], False),
        ("08 - Left ROI", visualization["left_roi"], False),
        ("09 - Right ROI", visualization["right_roi"], False),
        ("10 - Left Green CLAHE", visualization["left_green_clahe"], False),
        ("11 - Right Green CLAHE", visualization["right_green_clahe"], False),
        ("12 - Left Blackhat", visualization["left_blackhat"], False),
        ("13 - Right Blackhat", visualization["right_blackhat"], False),
        ("14 - Left Vessel Detection", visualization["left_vessel"], False),
        ("15 - Right Vessel Detection", visualization["right_vessel"], False),
    ]

    return _make_contact_sheet(panels, columns=3)


def create_method2_visualization(visualization, original_rgb):

    original = Image.fromarray(
        np.asarray(original_rgb, dtype=np.uint8)
    ).convert("RGB")

    mask = np.asarray(visualization["mask"])
    mask_image = _prepare_panel_image(
        mask,
        categorical=True
    )

    # Overlay segmentasi pada citra asli
    original_resized = original.resize(
        mask_image.size,
        Image.Resampling.LANCZOS
    )

    original_array = np.asarray(original_resized).copy()
    mask_array = np.asarray(mask_image)

    overlay_array = original_array.copy()
    segmented_pixels = mask > 0

    overlay_array[segmented_pixels] = (
        0.55 * original_array[segmented_pixels]
        + 0.45 * mask_array[segmented_pixels]
    ).astype(np.uint8)

    overlay = Image.fromarray(overlay_array)

    # Deteksi lingkaran iris dan pupil
    circle_image = original.copy()
    circle_draw = ImageDraw.Draw(circle_image)

    iris_circle = visualization["iris_circle"]
    pupil_circle = visualization["pupil_circle"]

    if iris_circle is not None:
        x, y, radius = iris_circle
        circle_draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            outline=(255, 60, 60),
            width=5
        )

    if pupil_circle is not None:
        x, y, radius = pupil_circle
        circle_draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            outline=(50, 255, 80),
            width=5
        )

    # ROI sclera
    roi_image = original.copy()
    roi_draw = ImageDraw.Draw(roi_image)

    for box, color in [
        (visualization["left_box"], (255, 220, 0)),
        (visualization["right_box"], (0, 220, 255)),
    ]:
        if box is not None:
            roi_draw.rectangle(
                tuple(int(v) for v in box),
                outline=color,
                width=5
            )

    panels = [
        ("01 - U-Net Segmentation Mask", mask, True),
        ("02 - Sclera Mask", visualization["sclera_mask"], False),
        ("03 - Iris Mask", visualization["iris_mask"], False),
        ("04 - Pupil Mask", visualization["pupil_mask"], False),
        ("05 - Segmentation Overlay", overlay, False),
        ("06 - Iris and Pupil Detection", circle_image, False),
        ("07 - Sclera ROI", roi_image, False),
        ("08 - Left Vessel Detection", visualization["left_vessel"], False),
        ("09 - Right Vessel Detection", visualization["right_vessel"], False),
    ]

    return _make_contact_sheet(panels, columns=3)



def show_method2_inference():
    st.markdown("### Analisis Metode 2")

    if st.session_state.uploaded_image is None:
        st.info("Unggah citra terlebih dahulu.")
        return

    if st.button(
        "Analyze with Method 2",
        type="primary",
        use_container_width=True,
        key="analyze_method2"
    ):
        try:
            image_rgb = np.array(
                st.session_state.uploaded_image.convert("RGB")
            )

            with st.spinner(
                "Menjalankan segmentasi U-Net dan klasifikasi enam model..."
            ):
                result = run_method2(image_rgb)

            st.session_state.method2_result = result
            st.success("Analisis Metode 2 selesai.")

        except Exception as error:
            st.session_state.method2_result = None
            st.error(f"Analisis gagal: {error}")
            st.exception(error)
            return

    result = st.session_state.method2_result

    if result is None:
        return

    st.divider()
    st.markdown("### Visualisasi Proses Metode 2")

    original_rgb = np.array(
        st.session_state.uploaded_image.convert("RGB")
    )

    combined_visualization = create_method2_visualization(
        result["visualization"],
        original_rgb
    )

    st.image(
        combined_visualization,
        caption="Visualisasi segmentasi U-Net dan ekstraksi fitur Method 2",
        use_container_width=True
    )

    st.divider()
    st.markdown("### Hasil Ekstraksi Fitur")

    features = result["features"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Ratio (Pupil/Iris)", f'{features["ratio"]:.6f}')
    c2.metric("MRL", f'{features["MRL"]:.6f}')
    c3.metric("RAP", f'{features["RAP"]:.6f}')

    st.divider()
    st.markdown("### Hasil Klasifikasi Keenam Model")

    predictions = result["predictions"]

    rows = []

    for name, output in predictions.items():
        row = {
            "Model": name,
            "Prediksi": output["class_name"]
        }

        probabilities = output.get("probabilities")

        if probabilities is not None:
            row["Probabilitas Normal (%)"] = round(
                probabilities.get("0", 0) * 100, 2
            )
            row["Probabilitas High (%)"] = round(
                probabilities.get("1", 0) * 100, 2
            )

        rows.append(row)

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    for name, output in predictions.items():
        st.markdown(
            f"**{name}:** {output['class_name']}"
        )

    st.info(
        "Catatan: hasil merupakan prediksi terhadap label operasional "
        "dataset penelitian, bukan pengukuran tekanan intraokular klinis "
        "dan bukan diagnosis glaukoma."
    )



def show_method1_inference():
    st.markdown("### Analisis Metode 1")

    if st.session_state.uploaded_image is None:
        st.info("Unggah citra terlebih dahulu.")
        return

    if st.button(
        "Analyze with Method 1",
        type="primary",
        use_container_width=True,
        key="analyze_method1"
    ):
        try:
            image_rgb = np.array(
                st.session_state.uploaded_image.convert("RGB")
            )

            with st.spinner(
                "Menjalankan ekstraksi fitur dan enam classifier..."
            ):
                result = run_method1(image_rgb)

            st.session_state.method1_result = result
            st.success("Analisis Metode 1 selesai.")

        except Exception as error:
            st.session_state.method1_result = None
            st.error(f"Analisis Metode 1 gagal: {error}")
            st.exception(error)
            return

    result = st.session_state.method1_result

    if result is None:
        return

    st.divider()
    st.markdown("### Visualisasi Proses Metode 1")

    combined_visualization = create_method1_visualization(
        result["visualization"]
    )

    st.image(
        combined_visualization,
        caption="Visualisasi tahapan pengolahan citra dan ekstraksi fitur Method 1",
        use_container_width=True
    )

    st.divider()
    st.markdown("### Hasil Ekstraksi Fitur")

    features = result["features"]

    c1, c2, c3 = st.columns(3)
    c1.metric("PIR (Pupil/Iris)", f'{features["ratio"]:.6f}')
    c2.metric("MRL", f'{features["mrl"]:.6f}')
    c3.metric("RAP", f'{features["rap"]:.6f}')

    st.markdown("### Hasil Klasifikasi Enam Model")

    predictions = result["predictions"]
    rows = []

    for name, output in predictions.items():
        probabilities = output.get("probabilities") or {}

        rows.append({
            "Model": name,
            "Prediksi": output["class_name"],
            "Probabilitas Normal (%)": (
                round(probabilities["0"] * 100, 2)
                if "0" in probabilities else "—"
            ),
            "Probabilitas High Pressure (%)": (
                round(probabilities["1"] * 100, 2)
                if "1" in probabilities else "—"
            )
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Catatan: hasil merupakan prediksi terhadap label operasional "
        "dataset penelitian, bukan pengukuran tekanan intraokular klinis "
        "dan bukan diagnosis glaukoma."
    )


def show_method3_inference():
    st.markdown("### Analisis Metode 3")

    if st.session_state.uploaded_image is None:
        st.info("Unggah citra terlebih dahulu.")
        return

    if st.button(
        "Analyze with Method 3",
        type="primary",
        use_container_width=True,
        key="analyze_method3"
    ):
        try:
            image_rgb = np.array(
                st.session_state.uploaded_image.convert("RGB")
            )

            with st.spinner("Menjalankan preprocessing dan klasifikasi ResNet50..."):
                result = run_method3(image_rgb)

            st.session_state.method3_result = result
            st.success("Analisis Metode 3 selesai.")

        except Exception as error:
            st.session_state.method3_result = None
            st.error(f"Analisis Metode 3 gagal: {error}")
            st.exception(error)
            return

    result = st.session_state.method3_result

    if result is None:
        return

    st.divider()
    st.markdown("### Hasil Klasifikasi ResNet50")

    st.success(f"Prediksi Metode 3: **{result['class_name']}**")

    probabilities = result["probabilities"]

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Probabilitas Normal",
        f"{probabilities['Normal'] * 100:.2f}%"
    )
    c2.metric(
        "Probabilitas High Pressure",
        f"{probabilities['High Pressure'] * 100:.2f}%"
    )
    c3.metric(
        "Threshold High Pressure",
        f"{result['threshold']:.4f}"
    )

    st.caption(
        f"Ukuran input model: {result['input_size']} × "
        f"{result['input_size']} piksel | Perangkat: {result['device']}"
    )

    st.info(
        "Catatan: probabilitas merupakan keluaran prediksi terhadap label "
        "operasional dataset penelitian, bukan probabilitas tekanan "
        "intraokular klinis dan bukan diagnosis glaukoma."
    )


def not_integrated_notice(number):
    st.warning(
        f"**Metode {number} belum terhubung ke model hasil training.** "
        "Antarmuka sudah siap, tetapi prediksi belum dijalankan agar website tidak menampilkan "
        "hasil simulasi atau prediksi palsu."
    )
    st.markdown(
        "Untuk mengaktifkannya, kita perlu menghubungkan checkpoint/model hasil training, "
        "preprocessing yang sama dengan eksperimen, urutan fitur, scaler, dan pemetaan label."
    )

# ---------- Pages ----------
if menu == "Dashboard":
    hero("Eye Image Classification System",
         "Demonstrasi tiga pendekatan klasifikasi citra mata berbasis image processing dan artificial intelligence.")
    st.markdown("### Ringkasan penelitian")
    st.write(
        "Aplikasi ini dirancang untuk menjalankan tiga pendekatan secara terpisah pada citra input yang sama. "
        "Setiap metode menghasilkan prediksi masing-masing; aplikasi tidak menggabungkan prediksi melalui voting."
    )
    cols = st.columns(3)
    descriptions = [
        ("METHOD 1", "Conventional Features + ML", "PIR, MRL, RAP dan classifier machine learning."),
        ("METHOD 2", "U-Net + Features + ML", "Segmentasi sclera, iris, pupil, dilanjutkan ekstraksi fitur dan klasifikasi."),
        ("METHOD 3", "ResNet50", "Klasifikasi citra end-to-end menggunakan CNN."),
    ]
    for col, (tag, title, desc) in zip(cols, descriptions):
        with col:
            st.markdown(f"""
            <div class="method-card">
              <div class="method-name">{tag}</div>
              <div class="method-title">{title}</div>
              <div class="muted">{desc}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("### Alur demonstrasi")
    st.write("1. Unggah satu citra mata frontal.")
    st.write("2. Jalankan Metode 1, Metode 2, dan Metode 3 pada citra yang sama.")
    st.write("3. Tinjau hasil setiap metode secara independen.")
    st.write("4. Bandingkan prediksi tanpa membuat keputusan gabungan.")
    st.info("Catatan ilmiah: keluaran merupakan prediksi terhadap label operasional dataset, bukan pengukuran tekanan intraokular klinis atau diagnosis glaukoma.")

elif menu == "Classification":
    hero("Classification", "Jalankan tiga metode secara independen pada satu citra input.")
    has_image = upload_panel()
    st.divider()
    st.markdown("### Hasil klasifikasi")
    st.caption("Setiap metode harus menggunakan model dan preprocessing hasil eksperimen yang sesuai.")
    c1, c2, c3 = st.columns(3)
    for col, n in zip([c1, c2, c3], [1, 2, 3]):
        with col:
            show_method_card(n)
    if has_image:
        st.markdown("### Eksekusi")
        show_method1_inference()
        st.divider()
        show_method2_inference()
        st.divider()
        show_method3_inference()
    else:
        st.info("Unggah citra terlebih dahulu.")

elif menu in ["Method 1", "Method 2", "Method 3"]:
    n = int(menu.split()[-1])
    title, desc = method_info(n)
    hero(f"Method {n}", title)
    st.write(desc)
    if n == 1:
        upload_panel()
        show_method1_inference()
    elif n == 2:
        upload_panel()
        show_method2_inference()
    else:
        upload_panel()
        show_method3_inference()

elif menu == "Comparison":
    hero(
        "Method Comparison",
        "Perbandingan hasil tiga metode pada satu citra input yang sama."
    )

    st.write(
        "Setiap metode dijalankan secara independen. "
        "Tidak ada voting atau penggabungan prediksi."
    )

    has_image = upload_panel()

    if has_image:
        if st.button(
            "Analyze All Methods",
            type="primary",
            use_container_width=True,
            key="analyze_all_methods"
        ):
            image_rgb = np.array(
                st.session_state.uploaded_image.convert("RGB")
            )

            # Bersihkan hasil sebelumnya sebelum analisis baru.
            st.session_state.method1_result = None
            st.session_state.method2_result = None
            st.session_state.method3_result = None

            try:
                with st.spinner(
                    "Menjalankan Metode 1, Metode 2, dan Metode 3..."
                ):
                    result1 = run_method1(image_rgb)
                    result2 = run_method2(image_rgb)
                    result3 = run_method3(image_rgb)

                st.session_state.method1_result = result1
                st.session_state.method2_result = result2
                st.session_state.method3_result = result3

                st.success(
                    "Ketiga metode berhasil dijalankan pada citra yang sama."
                )

            except Exception as error:
                st.error(f"Proses perbandingan gagal: {error}")
                st.exception(error)

        result1 = st.session_state.method1_result
        result2 = st.session_state.method2_result
        result3 = st.session_state.method3_result

        if (
            result1 is not None
            and result2 is not None
            and result3 is not None
        ):
            st.divider()
            st.markdown("### Hasil Perbandingan")

            rows = []

            # -------------------------------------------------
            # METHOD 1: ENAM CLASSIFIER
            # -------------------------------------------------
            for model_name, output in result1["predictions"].items():
                probabilities = output.get("probabilities") or {}

                rows.append({
                    "Metode": "Method 1",
                    "Model": model_name,
                    "Prediksi": output["class_name"],
                    "Normal (%)": (
                        round(float(probabilities["0"]) * 100, 2)
                        if "0" in probabilities else "—"
                    ),
                    "High Pressure (%)": (
                        round(float(probabilities["1"]) * 100, 2)
                        if "1" in probabilities else "—"
                    )
                })

            # -------------------------------------------------
            # METHOD 2: ENAM CLASSIFIER
            # -------------------------------------------------
            for model_name, output in result2["predictions"].items():
                probabilities = output.get("probabilities") or {}

                rows.append({
                    "Metode": "Method 2",
                    "Model": model_name,
                    "Prediksi": output["class_name"],
                    "Normal (%)": (
                        round(float(probabilities["0"]) * 100, 2)
                        if "0" in probabilities else "—"
                    ),
                    "High Pressure (%)": (
                        round(float(probabilities["1"]) * 100, 2)
                        if "1" in probabilities else "—"
                    )
                })

            # -------------------------------------------------
            # METHOD 3: RESNET50
            # -------------------------------------------------
            probabilities = result3["probabilities"]

            rows.append({
                "Metode": "Method 3",
                "Model": "ResNet50 Best",
                "Prediksi": result3["class_name"],
                "Normal (%)": round(
                    probabilities["Normal"] * 100, 2
                ),
                "High Pressure (%)": round(
                    probabilities["High Pressure"] * 100, 2
                )
            })

            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                use_container_width=True
            )

            st.markdown("### Ringkasan Hasil per Metode")

            col1, col2, col3 = st.columns(3)

            method1_classes = [
                output["class_name"]
                for output in result1["predictions"].values()
            ]

            method2_classes = [
                output["class_name"]
                for output in result2["predictions"].values()
            ]

            with col1:
                st.markdown("**Method 1**")
                st.write(
                    f"{method1_classes.count('Normal')} Normal"
                )
                st.write(
                    f"{method1_classes.count('High Pressure')} High Pressure"
                )

            with col2:
                st.markdown("**Method 2**")
                st.write(
                    f"{method2_classes.count('Normal')} Normal"
                )
                st.write(
                    f"{method2_classes.count('High Pressure')} High Pressure"
                )

            with col3:
                st.markdown("**Method 3 — ResNet50**")
                st.write(f"Prediksi: **{result3['class_name']}**")
                st.write(
                    f"Threshold: {result3['threshold']:.4f}"
                )

            st.info(
                "Catatan: probabilitas dan prediksi merupakan keluaran "
                "model terhadap label operasional dataset penelitian, "
                "bukan pengukuran tekanan intraokular klinis dan bukan "
                "diagnosis glaukoma. Hasil ketiga metode tidak digabungkan."
            )

        else:
            st.info(
                "Klik Analyze All Methods untuk menjalankan ketiga metode "
                "pada citra yang sama."
            )

    else:
        st.info("Unggah satu citra mata terlebih dahulu.")


elif menu == "About":
    hero("About This Research", "Informasi dan batasan penggunaan aplikasi demonstrasi.")
    st.markdown("### Tujuan aplikasi")
    st.write("Mendemonstrasikan dan membandingkan tiga pendekatan pengolahan serta klasifikasi citra mata pada satu antarmuka.")
    st.markdown("### Definisi keluaran")
    st.write("Kelas Normal dan High Pressure mengikuti label operasional yang digunakan dalam dataset penelitian.")
    st.markdown("### Batasan")
    st.write(
        "Aplikasi tidak mengukur tekanan intraokular (TIO/IOP), tidak menggantikan tonometer, "
        "dan tidak digunakan untuk menetapkan diagnosis glaukoma. Hasil hanya menunjukkan prediksi model "
        "terhadap label dataset."
    )
