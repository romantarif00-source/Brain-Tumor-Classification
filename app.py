
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="centered"
)

# White and Purple Theme
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #ffffff 0%, #f7f0ff 100%);
    color: #35234a;
}

.main .block-container {
    max-width: 850px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

.title {
    text-align: center;
    color: #7137b8;
    font-size: 40px;
    font-weight: 800;
}

.subtitle {
    text-align: center;
    color: #8765a7;
    font-size: 17px;
    margin-bottom: 25px;
}

h1, h2, h3 {
    color: #7137b8 !important;
}

.stButton > button {
    background: linear-gradient(90deg, #7137b8, #a56bda);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #57238f;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #b58add;
    border-radius: 15px;
    padding: 18px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

[data-testid="stProgressBar"] > div > div {
    background-color: #9254c8;
}

hr {
    border-color: #dfcef1;
}

</style>
""", unsafe_allow_html=True)


# Model path
MODEL_PATH = Path(__file__).parent / "models" / "mobilenetv2_final.keras"


# Load trained model
@st.cache_resource
def load_brain_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# Header
st.markdown(
    '<div class="title">🧠 Brain Tumor Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Deep Learning Based MRI Image Classification</div>',
    unsafe_allow_html=True
)

st.write("")

st.info("Upload an MRI image to get a model prediction.")

# Upload image
uploaded_file = st.file_uploader(
    "Choose an MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded MRI Image")
        st.image(
            image,
            caption="Your uploaded MRI image",
            width=350
        )

        if st.button("Analyze MRI Image", type="primary"):

            with st.spinner("Analyzing MRI image..."):

                model = load_brain_model()

                img = image.resize((224, 224))

                img_array = np.array(img).astype("float32") / 255.0

                img_array = img_array * 2.0 - 1.0

                img_array = np.expand_dims(img_array, axis=0)

                prediction = model.predict(
                    img_array,
                    verbose=0
                )

                class_names = [
                    "Meningioma",
                    "Glioma",
                    "Pituitary Tumor"
                ]

                predicted_index = int(np.argmax(prediction[0]))

                predicted_class = class_names[predicted_index]

                confidence = float(
                    prediction[0][predicted_index]
                ) * 100

            st.success("Prediction completed!")

            st.subheader("Prediction Result")

            st.markdown(f"## {predicted_class}")

            st.progress(int(confidence))

            st.write(
                f"Model Confidence: **{confidence:.2f}%**"
            )

            st.caption(
                "Confidence is the model's output score, "
                "not a measure of medical certainty."
            )

    except Exception as e:
        st.error("An error occurred while processing the image or loading the model.")
        st.code(str(e))


st.divider()

st.warning(
    "Educational and research prototype only. "
    "This tool is not intended for medical diagnosis."
)

st.caption(
    "Brain Tumor Classification | Deep Learning Project"
)
