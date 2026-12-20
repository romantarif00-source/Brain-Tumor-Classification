
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    text-align: center;
    color: #183153;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Load trained model
@st.cache_resource
def load_brain_model():
    return tf.keras.models.load_model(
        "models/mobilenetv2_final.keras"
    )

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

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded MRI Image")
    st.image(image, caption="Your uploaded image", width=350)

    if st.button("Analyze MRI Image", type="primary"):

        with st.spinner("Analyzing image..."):

            model = load_brain_model()

            img = image.resize((224, 224))

            img_array = np.array(img).astype("float32") / 255.0

            img_array = img_array * 2.0 - 1.0

            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array, verbose=0)

            class_names = [
                "Meningioma",
                "Glioma",
                "Pituitary Tumor"
            ]

            predicted_index = np.argmax(prediction[0])

            predicted_class = class_names[predicted_index]

            confidence = float(prediction[0][predicted_index]) * 100

        st.success("Prediction completed!")

        st.subheader("Prediction Result")

        st.markdown(f"## {predicted_class}")

        st.progress(int(confidence))

        st.write(f"Model Confidence: **{confidence:.2f}%**")

        st.caption(
            "Confidence is the model's output score, "
            "not a measure of medical certainty."
        )

st.divider()

st.warning(
    "Educational and research prototype only. "
    "This tool is not intended for medical diagnosis."
)

st.caption("Brain Tumor Classification | Deep Learning Project")
