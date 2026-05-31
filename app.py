import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix
from PIL import Image, ImageOps
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CNN Digit Classifier",
    page_icon="🔢",
    layout="wide"
)

st.title("🔢 Handwritten Digit Classifier")
st.write("Trains **Perceptron → ANN → CNN** on MNIST and lets you predict your own digit image.")
st.markdown("---")

# ─────────────────────────────────────────────
# LOAD DATA  (exact same as notebook)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_data():
    """
    Loads MNIST. Uses mnist_train.csv / mnist_test.csv if present in the
    project folder (same as notebook). Falls back to keras download.
    """
    import os
    if os.path.exists("mnist_train.csv") and os.path.exists("mnist_test.csv"):
        df       = pd.read_csv("mnist_train.csv")
        df_test  = pd.read_csv("mnist_test.csv")
        X_train  = df.drop("label", axis=1).values
        y_train  = df["label"].values
        X_test   = df_test.drop("label", axis=1).values
        y_test   = df_test["label"].values
    else:
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
        X_train = X_train.reshape(-1, 784)
        X_test  = X_test.reshape(-1, 784)

    return X_train, y_train, X_test, y_test


# ─────────────────────────────────────────────
# PREPROCESS  (exact same as notebook)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def preprocess(_X_train, _y_train, _X_test, _y_test):
    X_train = _X_train.astype("float32") / 255.0
    X_test  = _X_test.astype("float32")  / 255.0

    # flat 28x28 for Perceptron / ANN
    X_train_img = X_train.reshape(-1, 28, 28)
    X_test_img  = X_test.reshape(-1, 28, 28)

    # 28x28x1 for CNN
    X_train_cnn = X_train.reshape(-1, 28, 28, 1)
    X_test_cnn  = X_test.reshape(-1, 28, 28, 1)

    # one-hot labels
    y_train_cat = to_categorical(_y_train, 10)
    y_test_cat  = to_categorical(_y_test,  10)

    return X_train_img, X_test_img, X_train_cnn, X_test_cnn, y_train_cat, y_test_cat


# ─────────────────────────────────────────────
# TRAIN MODELS  (exact architectures from notebook)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_all(_X_train_img, _X_test_img, _X_train_cnn, _X_test_cnn,
              _y_train_cat, _y_test_cat):

    # ── Perceptron (notebook cell verbatim) ──
    perceptron = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(10, activation="softmax")
    ])
    perceptron.compile(optimizer="sgd",
                       loss="categorical_crossentropy",
                       metrics=["accuracy"])
    history_percp = perceptron.fit(
        _X_train_img, _y_train_cat,
        epochs=5, batch_size=32,
        validation_data=(_X_test_img, _y_test_cat),
        verbose=0
    )
    acc_percp = perceptron.evaluate(_X_test_img, _y_test_cat, verbose=0)[1]

    # ── ANN (notebook cell verbatim) ──
    ann = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(128, activation="relu"),
        Dense(64,  activation="relu"),
        Dense(10,  activation="softmax")
    ])
    ann.compile(optimizer="adam",
                loss="categorical_crossentropy",
                metrics=["accuracy"])
    history_ann = ann.fit(
        _X_train_img, _y_train_cat,
        epochs=5, batch_size=32,
        validation_data=(_X_test_img, _y_test_cat),
        verbose=0
    )
    acc_ann = ann.evaluate(_X_test_img, _y_test_cat, verbose=0)[1]

    # ── CNN (notebook cell verbatim) ──
    cnn = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(10, activation="softmax")
    ])
    cnn.compile(optimizer="adam",
                loss="categorical_crossentropy",
                metrics=["accuracy"])
    history_cnn = cnn.fit(
        _X_train_cnn, _y_train_cat,
        epochs=5, batch_size=32,
        validation_data=(_X_test_cnn, _y_test_cat),
        verbose=0
    )
    acc_cnn = cnn.evaluate(_X_test_cnn, _y_test_cat, verbose=0)[1]

    return (perceptron, history_percp, acc_percp,
            ann,        history_ann,   acc_ann,
            cnn,        history_cnn,   acc_cnn)


# ─────────────────────────────────────────────
# LOAD + TRAIN
# ─────────────────────────────────────────────
with st.spinner("Loading MNIST data…"):
    X_train_raw, y_train, X_test_raw, y_test = load_data()

with st.spinner("Preprocessing…"):
    X_train_img, X_test_img, X_train_cnn, X_test_cnn, y_train_cat, y_test_cat = \
        preprocess(X_train_raw, y_train, X_test_raw, y_test)

with st.spinner("Training Perceptron, ANN and CNN on MNIST (only once, cached after)…"):
    (perceptron, history_percp, acc_percp,
     ann,        history_ann,   acc_ann,
     cnn,        history_cnn,   acc_cnn) = train_all(
        X_train_img, X_test_img, X_train_cnn, X_test_cnn, y_train_cat, y_test_cat
    )

st.success("All three models trained successfully!")


# ─────────────────────────────────────────────
# SECTION 1 — ACCURACY COMPARISON
# ─────────────────────────────────────────────
st.subheader("📊 Model Accuracy Comparison")
col1, col2, col3 = st.columns(3)
col1.metric("Perceptron",  f"{acc_percp*100:.2f}%")
col2.metric("ANN",         f"{acc_ann*100:.2f}%")
col3.metric("CNN ★ Best",  f"{acc_cnn*100:.2f}%")

# Bar chart (same as notebook's final bar chart)
fig_bar, ax = plt.subplots(figsize=(6, 3))
models_list  = ["Perceptron", "ANN", "CNN"]
final_accs   = [acc_percp * 100, acc_ann * 100, acc_cnn * 100]
bars = ax.bar(models_list, final_accs, color=["#ff9999", "#66b3ff", "#99ff99"])
ax.set_title("Final Test Accuracy Comparison")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(80, 100)
for bar, acc in zip(bars, final_accs):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() - 0.8,
            f"{acc:.2f}%",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
st.pyplot(fig_bar)


# ─────────────────────────────────────────────
# SECTION 2 — TRAINING CURVES  (same as plot_training in notebook)
# ─────────────────────────────────────────────
st.subheader("📈 Training Curves")

def plot_training(history, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title(f"{title} — Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title(f"{title} — Loss")
    axes[1].legend()
    return fig

tab1, tab2, tab3 = st.tabs(["Perceptron", "ANN", "CNN"])
with tab1:
    st.pyplot(plot_training(history_percp, "Perceptron"))
with tab2:
    st.pyplot(plot_training(history_ann, "ANN"))
with tab3:
    st.pyplot(plot_training(history_cnn, "CNN"))

# Validation accuracy comparison across all models (same as notebook)
fig_cmp, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(history_percp.history["val_accuracy"], label="Perceptron")
ax2.plot(history_ann.history["val_accuracy"],   label="ANN")
ax2.plot(history_cnn.history["val_accuracy"],   label="CNN")
ax2.set_title("Validation Accuracy Comparison")
ax2.set_xlabel("Epochs")
ax2.set_ylabel("Val Accuracy")
ax2.legend()
st.pyplot(fig_cmp)


# ─────────────────────────────────────────────
# SECTION 3 — CONFUSION MATRIX  (same as notebook)
# ─────────────────────────────────────────────
st.subheader("🔲 CNN Confusion Matrix")
y_pred_cnn = np.argmax(cnn.predict(X_test_cnn, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred_cnn)
fig_cm, ax3 = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax3)
ax3.set_title("CNN Confusion Matrix")
ax3.set_xlabel("Predicted")
ax3.set_ylabel("True")
st.pyplot(fig_cm)


# ─────────────────────────────────────────────
# SECTION 4 — PREDICT YOUR OWN IMAGE
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("✍️ Predict Your Own Handwritten Digit")
st.write("Upload a photo of a handwritten digit (0–9). Works best with white digit on dark background or dark digit on white paper.")

uploaded_file = st.file_uploader("Upload digit image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("L")   # grayscale
    img = img.resize((28, 28))                      # resize to MNIST size

    arr = np.array(img).astype("float32") / 255.0

    # Auto-detect: MNIST expects white digit on black background (high pixel = digit)
    # If the image background is bright (mean > 0.5), invert it
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    flat_in  = arr.reshape(1, 28, 28)               # for Perceptron / ANN
    cnn_in   = arr.reshape(1, 28, 28, 1)            # for CNN

    col_img, col_res = st.columns([1, 2])

    with col_img:
        st.image(uploaded_file, caption="Your image", width=200)

    with col_res:
        pred_percp = np.argmax(perceptron.predict(flat_in, verbose=0))
        pred_ann   = np.argmax(ann.predict(flat_in, verbose=0))
        pred_cnn   = np.argmax(cnn.predict(cnn_in,  verbose=0))
        probs_cnn  = cnn.predict(cnn_in, verbose=0)[0]

        st.markdown(f"### CNN Prediction: **{pred_cnn}**")
        st.write(f"Perceptron: `{pred_percp}` | ANN: `{pred_ann}` | CNN: `{pred_cnn}`")

        st.write("**CNN Softmax Probabilities:**")
        prob_df = pd.DataFrame({
            "Digit": [str(i) for i in range(10)],
            "Confidence": probs_cnn
        }).set_index("Digit")
        st.bar_chart(prob_df)