
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="centered"
)

# ----------------------------------
# WHITE, PINK AND PURPLE THEME
# ----------------------------------

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(
        135deg,
        #ffffff 0%,
        #fff0f7 50%,
        #f3e8ff 100%
    );
    color: #974cae;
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
    color: #a044b5;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 8px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #d16b9e;
    font-size: 18px;
    margin-bottom: 25px;
}

/* Headings */
h1, h2, h3 {
    color: #a044b5 !important;
}

/* Normal Text */
p, label {
    color: #974cae;
}

/* Upload Box */
[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 2px dashed #d68ac2;
    border-radius: 16px;
    padding: 18px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #d65b9c,
        #9855c9
    );
    color: #ffffff;
    border: none;
    border-radius: 14px;
    padding: 12px 20px;
    font-weight: bold;
    width: 100%;
    transition: 0.3s;
}

/* Button Hover */
.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #b94387,
        #7940b0
    );
    color: #ffffff;
    border: none;
}

/* Progress Bar */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(
        90deg,
        #ed83b5,
        #a56bd5
    );
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 14px;
}

/* Divider */
hr {
    border-color: #edc5e2;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# MODEL PATH
# ----------------------------------

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mobilenetv2_final.keras"
)


# ----------------------------------
# LOAD TRAINED MODEL
# ----------------------------------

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


# ----------------------------------
# WEBSITE HEADER
# ----------------------------------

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


# ----------------------------------
# IMAGE UPLOAD
# ----------------------------------

uploaded_file = st.file_uploader(
    "Choose an MRI Image",
    type=["jpg", "jpeg", "png"]
)


# ----------------------------------
# IMAGE PROCESSING AND PREDICTION
# ----------------------------------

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

                # Predict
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

                # Get predicted class
                predicted_index = int(
                    np.argmax(prediction[0])
                )

                predicted_class = (
                    class_names[predicted_index]
                )

                # Confidence
                confidence = float(
                    prediction[0][predicted_index]
                ) * 100

            # ----------------------------------
            # DISPLAY RESULTS
            # ----------------------------------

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


# ----------------------------------
# FOOTER
# ----------------------------------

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
