
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="centered"
)

# ==========================================
# CUSTOM WHITE, PINK AND PURPLE THEME
# ==========================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(
        135deg,
        #ffffff 0%,
        #fff0f7 50%,
        #f3e8ff 100%
    ) !important;
    color: #a044a8 !important;
}

/* Main Container */
.main .block-container {
    max-width: 850px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

/* Main Title */
.title {
    text-align: center;
    color: #a044b5 !important;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 8px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #d16b9e !important;
    font-size: 18px;
    margin-bottom: 25px;
}

/* Headings */
h1, h2, h3 {
    color: #a044b5 !important;
}

/* Normal Text */
p, label {
    color: #a044a8 !important;
}

/* Info Box */
[data-testid="stAlert"] {
    background: #fff0f7 !important;
    border: 1px solid #e9a5cf !important;
    border-radius: 14px !important;
}

[data-testid="stAlert"] p {
    color: #a044a8 !important;
}

/* Upload Outer Box */
[data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 2px dashed #d68ac2 !important;
    border-radius: 16px !important;
    padding: 18px !important;
}

/* Upload Inner Area */
[data-testid="stFileUploaderDropzone"] {
    background: #fff5fb !important;
    border: 1px solid #edc5e2 !important;
    border-radius: 12px !important;
}

/* Upload Button */
[data-testid="stFileUploaderDropzone"] button {
    background: #f5d9ed !important;
    color: #a044b5 !important;
    border: 1px solid #d68ac2 !important;
    border-radius: 10px !important;
}

/* Upload Button Hover */
[data-testid="stFileUploaderDropzone"] button:hover {
    background: #edc5e2 !important;
    color: #8e3a9e !important;
}

/* Upload Text */
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {
    color: #a044a8 !important;
}

/* Uploaded File Details */
[data-testid="stFileUploaderFile"] {
    background: #fff5fb !important;
    border: 1px solid #edc5e2 !important;
    border-radius: 10px !important;
}

/* Analyze Button */
.stButton > button {
    background: linear-gradient(
        90deg,
        #e879b0,
        #a56bd5
    ) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 12px 20px !important;
    font-weight: bold !important;
    width: 100%;
}

/* Analyze Button Hover */
.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #cf5b99,
        #8950bd
    ) !important;
    color: #ffffff !important;
}

/* Progress Bar */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(
        90deg,
        #ed83b5,
        #a56bd5
    ) !important;
}

/* Divider */
hr {
    border-color: #edc5e2 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #bd70a5;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL FILE PATH
# ==========================================

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mobilenetv2_final.keras"
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_brain_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# ==========================================
# WEBSITE HEADER
# ==========================================

st.markdown(
    '<div class="title">🧠 Brain Tumor Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Deep Learning Based MRI Image Classification'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Upload an MRI image below to get a model prediction."
)


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Choose an MRI Image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# IMAGE PROCESSING AND PREDICTION
# ==========================================

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.subheader("Uploaded MRI Image")

        st.image(
            image,
            caption="Your uploaded MRI image",
            width=350
        )

        if st.button(
            "Analyze MRI Image",
            type="primary"
        ):

            with st.spinner(
                "Analyzing MRI image..."
            ):

                # Load model
                model = load_brain_model()

                # Resize image
                img = image.resize((224, 224))

                # Convert image to array
                img_array = np.array(
                    img
                ).astype("float32") / 255.0

                # MobileNetV2 preprocessing
                img_array = (
                    img_array * 2.0
                ) - 1.0

                # Add batch dimension
                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                # Model prediction
                prediction = model.predict(
                    img_array,
                    verbose=0
                )

                # Class names
                class_names = [
                    "Meningioma",
                    "Glioma",
                    "Pituitary Tumor"
                ]

                # Predicted class
                predicted_index = int(
                    np.argmax(prediction[0])
                )

                predicted_class = (
                    class_names[predicted_index]
                )

                # Confidence score
                confidence = float(
                    prediction[0][predicted_index]
                ) * 100

            # Display prediction
            st.success(
                "Prediction completed successfully!"
            )

            st.subheader("Prediction Result")

            st.markdown(
                f"## {predicted_class}"
            )

            st.progress(
                int(confidence)
            )

            st.write(
                f"Model Confidence: **{confidence:.2f}%**"
            )

            st.caption(
                "Confidence is the model's output score, "
                "not a measure of medical certainty."
            )

    except Exception as e:

        st.error(
            "An error occurred while loading the model "
            "or processing the image."
        )

        st.code(str(e))


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <p style="
        text-align:center;
        color:#bd70a5;
        font-size:13px;
    ">
    Educational research prototype only.
    Not intended for medical diagnosis.
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style="
        text-align:center;
        color:#a45bbd;
        font-size:14px;
        font-weight:bold;
    ">
    🧠 Brain Tumor Classification
    </p>
    """,
    unsafe_allow_html=True
)
