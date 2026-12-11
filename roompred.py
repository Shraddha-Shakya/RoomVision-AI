import streamlit as st
import os
import cv2
import numpy as np
import base64
import pandas as pd

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import Callback
from sklearn.model_selection import train_test_split


# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------
st.set_page_config(page_title="RoomVision AI",page_icon="🏠",layout="wide",initial_sidebar_state="collapsed")

# ----------------------------------
# BACKGROUND IMAGE
# ----------------------------------

def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()


background_path = "assets/background.jpg"

if os.path.exists(background_path):
    background = get_base64_image(background_path)

    background_css = f"""
    background-image:
    linear-gradient(
        rgba(18,35,52,0.68),
        rgba(18,35,52,0.68)
    ),
    url("data:image/jpeg;base64,{background}");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    """
else:
    background_css = """
    background: linear-gradient(135deg, #263746, #40596D);
    """

# ----------------------------------
# CUSTOM CSS
# ----------------------------------
st.markdown(f"""
<style>

.stApp {{
    {background_css}
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 2rem;
}}

h1, h2, h3, h4 {{
    color: #E4DCCF !important;
}}

p, label, span {{
    color: #E4DCCF;
}}

div[role="radiogroup"] {{
    justify-content: center;
    gap: 20px;
}}

div[role="radiogroup"] label {{
    background: rgba(255,255,255,0.10);
    padding: 10px 22px;
    border-radius: 10px;
    border: 1px solid rgba(185,201,213,0.30);
}}

/* --------------------------------
PILL SHAPE BUTTONS
-------------------------------- */

.stButton > button,
.stFormSubmitButton > button {{
    background: #7895A8 !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(185,201,213,0.45) !important;
    border-radius: 50px !important;
    padding: 12px 30px !important;
    min-height: 48px;
    font-weight: 600;
    width: 100%;
    transition: all 0.25s ease;
}}

.stButton > button:hover,
.stFormSubmitButton > button:hover {{
    background: #526F83 !important;
    color: #FFFFFF !important;
    border: 1px solid #B9C9D5 !important;
    border-radius: 50px !important;
    transform: translateY(-2px);
}}

.stButton > button:active,
.stFormSubmitButton > button:active {{
    transform: scale(0.98);
}}

/* --------------------------------
METRIC AND UPLOADER CARDS
-------------------------------- */

div[data-testid="stMetric"],
div[data-testid="stFileUploader"] {{
    background: rgba(255,255,255,0.12);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(185,201,213,0.30);
    border-radius: 15px;
    padding: 15px;
}}

/* --------------------------------
INPUT FIELDS
-------------------------------- */

.stTextInput input,
.stNumberInput input {{
    background: #F1F3F5;
    color: #263746;
    border-radius: 8px;
}}

.stSelectbox div[data-baseweb="select"] {{
    background: #F1F3F5;
    color: #263746;
    border-radius: 9px;
}}

/* --------------------------------
PROGRESS BAR
-------------------------------- */

.stProgress > div > div > div > div {{
    background-color: #66869A;
}}

/* --------------------------------
ALERT BOX
-------------------------------- */

div[data-testid="stAlert"] {{
    background: rgba(102,134,154,0.22);
    border: 1px solid rgba(185,201,213,0.35);
    border-radius: 12px;
}}

/* --------------------------------
FILE UPLOADER
-------------------------------- */

[data-testid="stFileUploader"] section {{
    background: rgba(255,255,255,0.08);
    border: 1px dashed rgba(185,201,213,0.55);
    border-radius: 12px;
}}

hr {{
    border-color: rgba(185,201,213,0.30);
}}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# PROJECT CONFIGURATION
# ----------------------------------

dataset_path = "C:/Users/shrad/OneDrive/Artificial Inteligence/roomdataset"

categories = [
    "bed_room",
    "dining_room",
    "living_room"
]

img_size = 64


# ----------------------------------
# HEADER
# ----------------------------------

st.markdown("""
<div style="
    text-align:center;
    padding-top:55px;
    padding-bottom:30px;
">

<h1 style="
    font-size:55px;
    letter-spacing:2px;
    color:#E4DCCF;
">
🏠 RoomVision AI
</h1>

<h3 style="
    color:#B9C9D5;
    font-size:24px;
    font-weight:400;
">
Intelligent Room Classification System
</h3>

<p style="
    font-size:17px;
    color:#E4DCCF;
">
Discover Your Space with Artificial Intelligence
</p>

</div>
""", unsafe_allow_html=True)


# ----------------------------------
# NAVIGATION
# ----------------------------------

menu = st.radio(
    "Navigation",
    ["Home", "Train Model", "Predict Room", "About"],
    horizontal=True, label_visibility="collapsed")

st.divider()
# ---------------------------------
# LOAD DATASET FUNCTION
# ----------------------------------

def load_dataset(dataset_path):

    x = []
    y = []

    for category in categories:

        folder_path = os.path.join(
            dataset_path,
            category)

        if not os.path.isdir(folder_path):
            raise FileNotFoundError(
                f"Folder not found: {folder_path}"
            )

        label = categories.index(category)

        for image_name in os.listdir(folder_path):

            image_path = os.path.join(
                folder_path,
                image_name
            )

            img = cv2.imread(image_path)

            if img is not None:

                img = cv2.resize(
                    img,
                    (img_size, img_size)
                )

                x.append(img)
                y.append(label)

    if len(x) == 0:
        raise ValueError("No images found in dataset!")

    x = np.array(x, dtype=np.float32) / 255.0
    y = np.array(y)

    return x, y


# ----------------------------------
# CREATE MLP MODEL
# ----------------------------------

def create_model():

    model = Sequential()

    model.add(
        Input(shape=(64, 64, 3))
    )

    model.add(Flatten())

    model.add(
        Dense(512, activation="relu")
    )

    model.add(
        Dense(256, activation="relu")
    )

    model.add(
        Dense(3, activation="softmax")
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==================================
# HOME PAGE
# ==================================

if menu == "Home":

    st.markdown("""
    <div style="
        text-align:center;
        padding:35px;
        background:rgba(255,255,255,0.10);
        border-radius:20px;
        backdrop-filter:blur(12px);
        border:1px solid rgba(185,201,213,0.30);
    ">

    <h2>Welcome to RoomVision AI</h2>

    <p style="font-size:18px;">
    An intelligent image classification application
    powered by Multilayer Perceptron.
    </p>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.subheader("✨ What Can You Do?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="
            background:rgba(255,255,255,0.10);
            padding:22px;
            border-radius:15px;
            text-align:center;
            border:1px solid rgba(185,201,213,0.30);
        ">

        <h2>🧠</h2>
        <h3>Train Model</h3>
        <p>Train your MLP classification model.</p>

        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="
            background:rgba(255,255,255,0.10);
            padding:22px;
            border-radius:15px;
            text-align:center;
            border:1px solid rgba(185,201,213,0.30);
        ">

        <h2>📊</h2>
        <h3>Evaluate</h3>
        <p>Analyze accuracy and loss graphs.</p>

        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="
            background:rgba(255,255,255,0.10);
            padding:22px;
            border-radius:15px;
            text-align:center;
            border:1px solid rgba(185,201,213,0.30);
        ">

        <h2>🔍</h2>
        <h3>Predict Room</h3>
        <p>Upload an image and predict its category.</p>

        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.subheader("🏠 Supported Room Categories")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("🛏️ Bedroom")

    with col2:
        st.info("🍽️ Dining Room")

    with col3:
        st.info("🛋️ Living Room")


# ==================================
# TRAIN MODEL PAGE
# ==================================

elif menu == "Train Model":

    st.header("🧠 Train Your MLP Model")

    st.write(
        "Configure your training parameters "
        "and train the room classification model."
    )

    col1, col2 = st.columns(2)

    with col1:
        epochs = st.number_input(
            "Number of Epochs",
            min_value=1,
            max_value=500,
            value=100
        )

    with col2:
        batch_size = st.selectbox(
            "Batch Size",
            [16, 32, 64, 128],
            index=1
        )

    if st.button("🚀 Start Training"):

        try:

            with st.spinner("Loading Dataset..."):
                x, y = load_dataset(dataset_path)

            st.success("Dataset Loaded Successfully!")

            counts = np.bincount(y, minlength=3)

            if np.any(counts < 2):
                st.error(
                    "Each category needs at least 2 images."
                )
                st.stop()

            st.subheader("📊 Dataset Information")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Images", len(x))
            col2.metric("Image Size", "64 × 64")
            col3.metric("Categories", 3)

            # Split Dataset

            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )

            y_train = to_categorical(
                y_train,
                num_classes=3
            )

            y_test = to_categorical(
                y_test,
                num_classes=3
            )

            st.write("Training Images:", len(x_train))
            st.write("Testing Images:", len(x_test))

            # Create Model

            model = create_model()

            st.subheader("Model Architecture")

            st.code("""
Input Layer:       64 × 64 × 3
Flatten Layer:     12,288 Features
Hidden Layer 1:    512 Neurons (ReLU)
Hidden Layer 2:    256 Neurons (ReLU)
Output Layer:      3 Neurons (Softmax)

Optimizer: Adam
Loss: Categorical Crossentropy
            """)

            # Training Progress

            st.subheader("⚙️ Training Progress")

            progress = st.progress(0)
            status = st.empty()

            class StreamlitCallback(Callback):

                def on_epoch_end(self, epoch, logs=None):

                    progress.progress(
                        (epoch + 1) / int(epochs)
                    )

                    status.write(
                        f"Epoch {epoch + 1}/{epochs} | "
                        f"Accuracy: {logs['accuracy']:.4f}"
                    )

            history = model.fit(
                x_train,
                y_train,
                epochs=int(epochs),
                batch_size=int(batch_size),
                verbose=0,
                callbacks=[StreamlitCallback()]
            )

            st.success("Model Training Completed!")

            # Evaluate Model

            loss, accuracy = model.evaluate(
                x_test,
                y_test,
                verbose=0
            )

            st.subheader("📈 Model Evaluation")

            col1, col2 = st.columns(2)

            col1.metric(
                "Test Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            col2.metric(
                "Test Loss",
                f"{loss:.4f}"
            )

            # Accuracy Graph

            st.subheader("Training Accuracy")

            accuracy_df = pd.DataFrame({
                "Accuracy": history.history["accuracy"]
            })

            st.line_chart(accuracy_df)

            # Loss Graph

            st.subheader("Training Loss")

            loss_df = pd.DataFrame({
                "Loss": history.history["loss"]
            })

            st.line_chart(loss_df)

            # Save Model

            model.save("model.keras")

            st.success("Model Saved Successfully!")

            st.balloons()

        except Exception as e:
            st.error(f"Error: {e}")


# ==================================
# PREDICT ROOM PAGE
# ==================================

elif menu == "Predict Room":

    st.header("🔍 Room Image Prediction")

    st.write(
        "Upload any room image to identify "
        "whether it is a Bedroom, Dining Room or Living Room."
    )

    uploaded_file = st.file_uploader(
        "Upload Your Room Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        img = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if img is not None:

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    cv2.cvtColor(
                        img,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Uploaded Room Image",
                    use_container_width=True
                )

            with col2:

                st.subheader("Prediction")

                if st.button("✨ Predict Room"):

                    if os.path.exists("model.keras"):

                        model = load_model("model.keras")

                        resized_img = cv2.resize(
                            img,
                            (64, 64)
                        )

                        resized_img = (
                            resized_img.astype("float32") / 255.0
                        )

                        resized_img = np.expand_dims(
                            resized_img,
                            axis=0
                        )

                        prediction = model.predict(
                            resized_img,
                            verbose=0
                        )

                        predicted_class = np.argmax(
                            prediction[0]
                        )

                        confidence = (
                            prediction[0][predicted_class] * 100
                        )

                        room_name = categories[
                            predicted_class
                        ].replace("_", " ").title()

                        st.success(
                            f"Predicted Room: {room_name}"
                        )

                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.subheader("All Class Probabilities")

                        probability_df = pd.DataFrame({
                            "Room": [
                                c.replace("_", " ").title()
                                for c in categories
                            ],
                            "Probability": prediction[0] * 100
                        })

                        st.bar_chart(
                            probability_df.set_index("Room")
                        )

                    else:
                        st.error(
                            "Please train your model first!"
                        )

        else:
            st.error("Unable to read uploaded image.")


# ==================================
# ABOUT PAGE
# ==================================

elif menu == "About":

    st.header("ℹ️ About RoomVision AI")

    st.write("""
    RoomVision AI is an image classification application
    developed using Artificial Intelligence and Deep Learning.

    It uses a Multilayer Perceptron (MLP) model to classify
    room images into three categories.
    """)

    st.subheader("🧠 Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - TensorFlow / Keras
    - OpenCV
    - NumPy
    - Scikit-learn
    """)

    st.subheader("⚙️ Model Information")

    st.markdown("""
    - Algorithm: Multilayer Perceptron
    - Input Image Size: 64 × 64
    - Hidden Layers: 512 and 256 Neurons
    - Hidden Activation: ReLU
    - Output Activation: Softmax
    - Optimizer: Adam
    - Loss Function: Categorical Crossentropy
    """)

    st.subheader("🏠 Classification Categories")

    st.write("""
    1. Bedroom
    2. Dining Room
    3. Living Room
    """)


# ----------------------------------
# FOOTER
# ----------------------------------

st.markdown("""
<br><br>

<div style="
    text-align:center;
    padding:20px;
    background:rgba(255,255,255,0.10);
    border-radius:12px;
">

<p style="color:#E4DCCF;">
Developed with ❤️ using Python, TensorFlow and Streamlit
</p>

<p style="color:#B9C9D5;">
RoomVision AI | Intelligent Room Classification
</p>

</div>
""", unsafe_allow_html=True)