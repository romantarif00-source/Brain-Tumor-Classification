
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NeuroScan AI | Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# COLOR THEME
# ==========================================

PINK = "#E879B0"
PURPLE = "#A56BD5"
DARK_PURPLE = "#793B9B"
LIGHT_PINK = "#FFF0F7"
LIGHT_PURPLE = "#F3E8FF"
TEXT = "#864B9C"
MUTED = "#B16EAA"

# ==========================================
# CUSTOM PROFESSIONAL GUI
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #ffffff 0%,
        #fff0f7 48%,
        #f3e8ff 100%
    );
    color: #864B9C;
}

html, body, [class*="css"] {
    color: #864B9C !important;
    font-family: Arial, sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    background: transparent;
}

.main .block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, p, label, span, small {
    color: #864B9C;
}

.hero {
    background: linear-gradient(
        110deg,
        #FCE4F1,
        #F0E2FF
    );
    padding: 35px 25px;
    border-radius: 25px;
    text-align: center;
    border: 1px solid #EDC5E2;
    box-shadow: 0 8px 25px rgba(165, 107, 213, 0.10);
    margin-bottom: 25px;
}

.hero h1 {
    color: #923EAA !important;
    font-size: 40px;
    font-weight: 850;
    margin-bottom: 8px;
}

.hero p {
    color: #B45F9D !important;
    font-size: 17px;
}

.section-title {
    color: #923EAA !important;
    font-size: 23px;
    font-weight: 800;
    margin: 15px 0;
}

.panel {
    background: rgba(255,255,255,0.85);
    border: 1px solid #EBC9E8;
    border-radius: 20px;
    padding: 22px;
    box-shadow: 0 6px 20px rgba(165,107,213,0.08);
}

.result-card {
    background: linear-gradient(
        120deg,
        #FFE5F2,
        #EFE2FF
    );
    border: 2px solid #DCA7D8;
    border-radius: 22px;
    padding: 27px;
    text-align: center;
    margin: 18px 0;
}

.result-label {
    color: #B15A9B !important;
    font-size: 15px;
    font-weight: 700;
}

.result-name {
    color: #853B9F !important;
    font-size: 34px;
    font-weight: 850;
    margin: 10px 0;
}

.confidence {
    color: #A34C9C !important;
    font-size: 21px;
    font-weight: 800;
}

.info-card {
    background: #FFFFFF;
    border: 1px solid #EBC9E8;
    border-radius: 16px;
    padding: 17px;
    text-align: center;
    min-height: 105px;
}

.info-number {
    color: #9846B2 !important;
    font-size: 25px;
    font-weight: 850;
}

.info-label {
    color: #B16EAA !important;
    font-size: 13px;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 2px dashed #D68AC2 !important;
    border-radius: 18px !important;
    padding: 15px !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #FFF5FB !important;
    border: 1px solid #EDC5E2 !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #F5D9ED !important;
    color: #923EAA !important;
    border: 1px solid #D68AC2 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #864B9C !important;
}

[data-testid="stFileUploaderFile"] {
    background: #FFF0F7 !important;
    border: 1px solid #EBC9E8 !important;
    border-radius: 10px !important;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #E879B0,
        #A56BD5
    ) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 13px !important;
    min-height: 48px;
    font-size: 16px !important;
    font-weight: 800 !important;
    box-shadow: 0 5px 14px rgba(165,107,213,0.18);
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #CF5B99,
        #8950BD
    ) !important;
    color: #FFFFFF !important;
}

[data-testid="stProgressBar"] > div {
    background: #F3D9EE !important;
    border-radius: 20px;
}

[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(
        90deg,
        #E879B0,
        #A56BD5
    ) !important;
    border-radius: 20px;
}

[data-testid="stAlert"] {
    background: #FFF0F7 !important;
    border: 1px solid #E9A5CF !important;
    border-radius: 14px !important;
}

[data-testid="stAlert"] * {
    color: #864B9C !important;
}

[data-testid="stSpinner"] * {
    color: #9846B2 !important;
}

hr {
    border-color: #EDC5E2 !important;
}

.footer {
    text-align: center;
    color: #B16EAA !important;
    padding: 20px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mobilenetv2_final.keras"
)

CLASS_NAMES = [
    "Meningioma",
    "Glioma",
    "Pituitary Tumor"
]

IMAGE_SIZE = (224, 224)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_brain_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image
    ).astype(np.float32)

    # MobileNetV2 preprocessing
    image_array = (
        image_array / 127.5
    ) - 1.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# MODEL PREDICTION
# ==========================================

def predict_tumor(model, image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    scores = np.asarray(
        predictions[0],
        dtype=np.float64
    ).flatten()

    if len(scores) != len(CLASS_NAMES):
        raise ValueError(
            "Model output does not match the 3 classes."
        )

    if not np.all(np.isfinite(scores)):
        raise ValueError("Model returned invalid scores.")

    # Convert logits to probabilities if necessary
    if (
        np.any(scores < 0)
        or np.any(scores > 1)
        or not np.isclose(np.sum(scores), 1.0, atol=0.01)
    ):
        scores = tf.nn.softmax(scores).numpy()

    predicted_index = int(np.argmax(scores))

    return (
        CLASS_NAMES[predicted_index],
        float(scores[predicted_index]) * 100,
        scores * 100
    )


# ==========================================
# HERO HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🧠 NeuroScan AI</h1>
    <p>Advanced Brain Tumor Classification Using Deep Learning</p>
    <p>✨ Powered by MobileNetV2 | MRI Image Analysis ✨</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# PROJECT INFORMATION
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">3</div>
        <div class="info-label">Tumor Classes</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">224 × 224</div>
        <div class="info-label">Input Image Size</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">AI</div>
        <div class="info-label">MobileNetV2 Model</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")


# ==========================================
# IMAGE UPLOAD SECTION
# ==========================================

st.markdown(
    '<div class="section-title">📤 Upload Your MRI Image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="panel">',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Select a brain MRI image",
    type=["jpg", "jpeg", "png"],
    help="Upload an MRI image in JPG, JPEG or PNG format."
)

st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# IMAGE PREVIEW AND ANALYSIS
# ==========================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.write("")

        left, right = st.columns([1, 1])

        with left:

            st.markdown(
                '<div class="section-title">🖼️ MRI Preview</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                caption="Uploaded Brain MRI Image",
                use_container_width=True
            )

        with right:

            st.markdown(
                '<div class="section-title">🔬 Image Analysis</div>',
                unsafe_allow_html=True
            )

            st.markdown("""
            <div class="panel">
                <h3>Ready for Analysis ✨</h3>
                <p>Your MRI image has been uploaded successfully.</p>
                <p>Click the button below to run the trained AI model.</p>
            </div>
            """, unsafe_allow_html=True)

            st.write("")

            analyze = st.button(
                "✨ Analyze MRI Image",
                use_container_width=True
            )

        if analyze:

            with st.spinner(
                "🧠 AI model is analyzing your MRI image..."
            ):

                model = load_brain_model()

                predicted_class, confidence, scores = (
                    predict_tumor(model, image)
                )

            st.session_state["prediction_result"] = {
                "class": predicted_class,
                "confidence": confidence,
                "scores": scores
            }

        # ======================================
        # DISPLAY PREDICTION RESULT
        # ======================================

        if "prediction_result" in st.session_state:

            result = st.session_state["prediction_result"]

            st.divider()

            st.markdown(
                '<div class="section-title">🎯 Classification Results</div>',
                unsafe_allow_html=True
            )

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">
                    PREDICTED TUMOR CLASS
                </div>
                <div class="result-name">
                    {result["class"]}
                </div>
                <div class="confidence">
                    {result["confidence"]:.2f}% Confidence
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ==================================
            # ALL CLASS SCORES
            # ==================================

            st.markdown(
                '<div class="section-title">📊 Class-wise Confidence Scores</div>',
                unsafe_allow_html=True
            )

            for class_name, score in zip(
                CLASS_NAMES,
                result["scores"]
            ):

                st.markdown(
                    f"**{class_name} — {score:.2f}%**"
                )

                st.progress(
                    int(np.clip(score, 0, 100))
                )

            st.write("")

            st.success(
                "MRI image classification completed successfully!"
            )

            st.caption(
                "These percentages represent model output scores, "
                "not medically validated probabilities."
            )

    except Exception as error:

        st.error(
            "Unable to analyze this image. Please check the model file and image."
        )

        st.code(str(error))

else:

    st.info(
        "👆 Please upload an MRI image to begin classification."
    )


# ==========================================
# RESET BUTTON
# ==========================================

if "prediction_result" in st.session_state:

    if st.button(
        "🔄 Reset / Analyze Another Image"
    ):

        del st.session_state["prediction_result"]

        st.rerun()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <h3>🧠 NeuroScan AI</h3>
    <p>Brain Tumor Classification Using Deep Learning</p>
    <p>Built with Python | TensorFlow | Streamlit | MobileNetV2</p>
    <p>Educational research prototype only. Not intended for medical diagnosis.</p>
</div>
""", unsafe_allow_html=True)
