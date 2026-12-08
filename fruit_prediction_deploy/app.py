
import json
import numpy as np
import pandas as pd
import cv2
import joblib
import streamlit as st
from pathlib import Path
from PIL import Image

from common import hand_features, IMG


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Fruit Prediction",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

METRICS_PATH = RESULTS_DIR / "metrics.json"
RF_MODEL_PATH = MODELS_DIR / "rf.joblib"
CNN_MODEL_PATH = MODELS_DIR / "cnn.keras"


# ------------------------------------------------------------
# LOAD PROJECT INFORMATION
# ------------------------------------------------------------

with open(METRICS_PATH, "r") as file:
    meta = json.load(file)

classes = meta["classes"]


# ------------------------------------------------------------
# LOAD TRAINED MODELS
# ------------------------------------------------------------

@st.cache_resource
def load_models():

    import tensorflow as tf

    rf = joblib.load(RF_MODEL_PATH)

    cnn = tf.keras.models.load_model(
        CNN_MODEL_PATH
    )

    return rf, cnn


# ------------------------------------------------------------
# WEBSITE HEADER
# ------------------------------------------------------------

st.title("Fruit Prediction System")

st.write(
    "Upload a fruit image to identify its category "
    "using machine learning and deep learning."
)

st.divider()


# ------------------------------------------------------------
# WEBSITE SECTIONS
# ------------------------------------------------------------

prediction_tab, about_tab = st.tabs([
    "Fruit Prediction",
    "About Project"
])


# ============================================================
# SECTION 1: FRUIT PREDICTION
# ============================================================

with prediction_tab:

    st.header("Fruit Prediction")

    st.write(
        "Upload an image of an Apple, Banana, Orange, "
        "Strawberry, or Kiwi."
    )

    uploaded_file = st.file_uploader(
        "Upload Fruit Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(
                uploaded_file
            ).convert("RGB")

            original = np.array(image)

            processed = cv2.resize(
                original,
                (IMG, IMG)
            )

            st.image(
                original,
                caption="Uploaded Fruit Image",
                width=300
            )

            if st.button(
                "Predict Fruit",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Analyzing image..."):

                    rf, cnn = load_models()

                    rf_prob = rf.predict_proba(
                        [hand_features(processed)]
                    )[0]

                    cnn_prob = cnn.predict(
                        processed[None],
                        verbose=0
                    )[0]

                    rf_index = int(np.argmax(rf_prob))
                    cnn_index = int(np.argmax(cnn_prob))

                st.divider()

                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("Random Forest")

                    st.success(classes[rf_index])

                    st.write(
                        f"Confidence: {rf_prob[rf_index]:.2%}"
                    )

                    st.write("Class Probabilities")

                    st.bar_chart(
                        pd.Series(
                            rf_prob,
                            index=classes
                        )
                    )

                with col2:

                    st.subheader("MobileNetV2")

                    st.success(classes[cnn_index])

                    st.write(
                        f"Confidence: {cnn_prob[cnn_index]:.2%}"
                    )

                    st.write("Class Probabilities")

                    st.bar_chart(
                        pd.Series(
                            cnn_prob,
                            index=classes
                        )
                    )

                if rf_index == cnn_index:

                    st.info(
                        "Both models predicted the same fruit."
                    )

                else:

                    st.warning(
                        "The two models produced different predictions."
                    )

        except Exception as e:

            st.error(
                f"An error occurred: {str(e)}"
            )

    else:

        st.info(
            "Please upload a fruit image to start prediction."
        )


# ============================================================
# SECTION 2: ABOUT PROJECT
# ============================================================

with about_tab:

    st.header("About Project")

    st.write("""
    The Fruit Prediction System is a machine learning project
    designed to identify different types of fruits from digital
    images.

    This system uses image processing, handcrafted feature
    extraction, machine learning, and deep learning techniques
    to classify fruit images into five categories.
    """)

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Identify fruit categories from uploaded images.
    - Apply image preprocessing techniques.
    - Extract handcrafted image features.
    - Implement machine learning and deep learning models.
    - Compare the prediction performance of two models.
    """)

    st.divider()

    st.subheader("Dataset Information")

    st.write("Dataset Name: Fruit Images Dataset")

    st.markdown(
        "Dataset Source: "
        "[Fruit Images Dataset on GitHub]"
        "(https://github.com/Horea94/Fruit-Images-Dataset)"
    )

    st.write("The project uses five main fruit categories:")

    for fruit in classes:
        st.write(f"- {fruit}")

    st.divider()

    st.subheader("Implemented Models")

    st.markdown("""
    **1. Random Forest**

    Random Forest uses handcrafted image features, including
    HSV color histograms, RGB statistics, and Histogram of
    Oriented Gradients (HOG).

    **2. MobileNetV2**

    MobileNetV2 uses transfer learning with pretrained
    ImageNet weights to automatically learn image features
    and classify fruit images.
    """)

    st.divider()

    st.subheader("Project Workflow")

    st.write("""
    Dataset Collection → Image Preprocessing →
    Feature Extraction → Model Training →
    Model Evaluation → Fruit Prediction
    """)

    st.divider()

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - TensorFlow and Keras
    - OpenCV
    - Scikit-learn
    - Streamlit
    - NumPy
    - Pandas
    - Matplotlib
    """)

    st.divider()

    st.caption(
        "Fruit Prediction System | Machine Learning Project"
    )
