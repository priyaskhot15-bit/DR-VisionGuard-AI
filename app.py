
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd

from PIL import Image
from datetime import datetime


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DR VisionGuard AI",
    page_icon="👁️",
    layout="wide"
)


# =========================================================
# 2. MODEL PATH AND CLASS NAMES
# =========================================================

MODEL_PATH = "DR_VisionGuard_CNN.keras"

CLASS_NAMES = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

CLASS_DESCRIPTIONS = {
    "No DR": "The model predicts no diabetic retinopathy.",
    "Mild DR": "The model predicts mild diabetic retinopathy.",
    "Moderate DR": "The model predicts moderate diabetic retinopathy.",
    "Severe DR": "The model predicts severe diabetic retinopathy.",
    "Proliferative DR": "The model predicts proliferative diabetic retinopathy."
}


# =========================================================
# 3. WEBSITE DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f8fb;
}

.main-title {
    background: linear-gradient(90deg, #102a43, #087e8b);
    padding: 28px;
    border-radius: 14px;
    color: white;
    text-align: center;
    margin-bottom: 20px;
}

.main-title h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.main-title p {
    color: #e0f7fa;
    font-size: 16px;
}

.info-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #087e8b;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    text-align: center;
    min-height: 110px;
}

.result-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #dce7ef;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

.section-title {
    color: #102a43;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.footer {
    background-color: #102a43;
    color: white;
    text-align: center;
    padding: 18px;
    border-radius: 10px;
    margin-top: 30px;
}

.small-note {
    color: #526777;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HEADER
# =========================================================

st.markdown("""
<div class="main-title">
    <h1>DR VisionGuard AI</h1>
    <p>AI-Based Diabetic Retinopathy Detection and Classification</p>
    <p>Retinal Image Analysis Using Convolutional Neural Networks</p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 5. INFORMATION CARDS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>👁️</h3>
        <b>Retinal Image Analysis</b>
        <p class="small-note">Upload a retinal fundus image</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>🧠</h3>
        <b>CNN Classification</b>
        <p class="small-note">Five-category model prediction</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>📊</h3>
        <b>Grad-CAM Visualization</b>
        <p class="small-note">Visual explanation of model activation</p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 6. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


try:
    model = load_model()
    st.success("CNN model loaded successfully.")

except Exception as e:
    st.error("Unable to load the trained model.")
    st.code(str(e))
    st.stop()


# =========================================================
# 7. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    rgb_image = image.convert("RGB")

    resized_image = rgb_image.resize((224, 224))

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    input_tensor = np.expand_dims(
        image_array,
        axis=0
    )

    return input_tensor


# =========================================================
# 8. BUILD CONNECTED GRAD-CAM MODEL
# =========================================================

@st.cache_resource
def build_gradcam_model():

    gradcam_input = tf.keras.Input(
        shape=(224, 224, 3),
        name="gradcam_input"
    )

    x = gradcam_input

    last_conv_output = None
    final_dense_input = None

    for layer in model.layers:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        # Capture input to the final classification layer
        if layer.name == "dense_3":
            final_dense_input = x

        # Apply the layer to maintain one connected graph
        x = layer(x, training=False)

        # Capture last convolution layer output
        if layer.name == "last_conv":
            last_conv_output = x

    if last_conv_output is None:
        raise ValueError("Layer 'last_conv' was not found.")

    if final_dense_input is None:
        raise ValueError("Layer 'dense_3' was not found.")

    gradcam_model = tf.keras.Model(
        inputs=gradcam_input,
        outputs=[
            last_conv_output,
            final_dense_input
        ],
        name="connected_gradcam_model"
    )

    return gradcam_model


# =========================================================
# 9. GENERATE GRAD-CAM
# =========================================================

def generate_gradcam(
    input_tensor,
    predicted_class,
    original_image
):

    gradcam_model = build_gradcam_model()

    dense_layer = model.get_layer("dense_3")

    with tf.GradientTape() as tape:

        conv_outputs, dense_input = gradcam_model(
            input_tensor,
            training=False
        )

        # Calculate pre-softmax class score
        logits = tf.linalg.matmul(
            dense_input,
            dense_layer.kernel
        )

        if dense_layer.use_bias:
            logits = tf.nn.bias_add(
                logits,
                dense_layer.bias
            )

        class_score = logits[:, predicted_class]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Gradients are not connected to the last convolution layer."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    feature_maps = conv_outputs[0]
    weights = pooled_gradients[0]

    raw_cam = tf.reduce_sum(
        feature_maps * weights[tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    raw_cam_array = raw_cam.numpy()

    # Collect diagnostic information
    debug_info = {
        "Gradient minimum": float(tf.reduce_min(gradients).numpy()),
        "Gradient maximum": float(tf.reduce_max(gradients).numpy()),
        "CAM minimum": float(np.min(raw_cam_array)),
        "CAM maximum": float(np.max(raw_cam_array)),
        "CAM mean": float(np.mean(raw_cam_array)),
        "Positive CAM pixels": int(
            np.sum(raw_cam_array > 0)
        ),
        "Feature map shape": str(conv_outputs.shape),
        "Final layer activation": dense_layer.activation.__name__,
        "Predicted class index": int(predicted_class)
    }

    print("\n========== UPDATED GRAD-CAM DEBUG ==========")

    for key, value in debug_info.items():
        print(f"{key}: {value}")

    print("============================================\n")

    if not np.isfinite(raw_cam_array).all():
        raise ValueError("Grad-CAM contains invalid values.")

    # Standard positive Grad-CAM
    cam = np.maximum(raw_cam_array, 0)

    maximum = float(np.max(cam))

    if maximum < 1e-10:
        raise ValueError(
            "The Grad-CAM has no positive activation. "
            "Please check the diagnostic values."
        )

    # Normalize
    cam = cam / maximum

    # Resize to model input size
    cam = cv2.resize(
        cam,
        (224, 224),
        interpolation=cv2.INTER_LINEAR
    )

    cam = np.clip(cam, 0, 1)

    # Generate heatmap
    heatmap_uint8 = np.uint8(255 * cam)

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    # Preserve original image
    original_array = np.asarray(
        original_image.convert("RGB")
    ).copy()

    height, width = original_array.shape[:2]

    heatmap_overlay = cv2.resize(
        heatmap_color,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    # Blend heatmap with original image
    overlay = cv2.addWeighted(
        original_array,
        0.65,
        heatmap_overlay,
        0.35,
        0
    )

    return (
        Image.fromarray(heatmap_color),
        Image.fromarray(overlay),
        debug_info
    )


# =========================================================
# 10. IMAGE UPLOAD
# =========================================================

st.markdown(
    '<div class="section-title">📤 Upload Retinal Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)


# =========================================================
# 11. PREDICTION AND RESULTS
# =========================================================

if uploaded_file is not None:

    try:

        original_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.markdown(
            '<div class="section-title">🖼️ Uploaded Image</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                original_image,
                caption="Original Retinal Image",
                use_container_width=True
            )

        with col2:
            st.markdown("### Image Information")

            st.write("**File name:**", uploaded_file.name)

            st.write(
                "**Image dimensions:**",
                f"{original_image.width} × {original_image.height}"
            )

            st.write("**Image format:**", original_image.format or "Unknown")

        # Preprocessing
        input_tensor = preprocess_image(original_image)

        # Prediction
        predictions = model.predict(
            input_tensor,
            verbose=0
        )

        probabilities = predictions[0]

        if len(probabilities) != 5:
            raise ValueError(
                "Model output does not contain five classes."
            )

        predicted_class = int(np.argmax(probabilities))

        predicted_label = CLASS_NAMES[predicted_class]

        confidence = float(
            probabilities[predicted_class]
        ) * 100

        # -------------------------------------------------
        # PREDICTION RESULT
        # -------------------------------------------------

        st.markdown("---")

        st.markdown(
            '<div class="section-title">🔍 Prediction Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">
                <h2 style="color:#087e8b;">{predicted_label}</h2>
                <h3>Model confidence: {confidence:.2f}%</h3>
                <p>{CLASS_DESCRIPTIONS[predicted_label]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if predicted_class == 0:
            st.info(
                "The model predicted No DR for this image. "
                "This result does not rule out disease."
            )
        else:
            st.warning(
                "The model predicted a DR category. "
                "A qualified eye-care professional must assess the image."
            )

        # -------------------------------------------------
        # CLASS SCORES
        # -------------------------------------------------

        st.markdown(
            '<div class="section-title">📊 Class Prediction Scores</div>',
            unsafe_allow_html=True
        )

        score_df = pd.DataFrame({
            "DR Stage": CLASS_NAMES,
            "Score (%)": probabilities * 100
        })

        st.bar_chart(
            score_df.set_index("DR Stage")
        )

        st.dataframe(
            score_df.style.format({
                "Score (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        # -------------------------------------------------
        # DOWNLOADABLE REPORT
        # -------------------------------------------------

        st.markdown(
            '<div class="section-title">📄 Prediction Report</div>',
            unsafe_allow_html=True
        )

        report = f"""
DR VISIONGUARD AI - PREDICTION REPORT

Date and Time:
{datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

Image Name:
{uploaded_file.name}

Predicted Category:
{predicted_label}

Model Confidence:
{confidence:.2f}%

CLASS SCORES:
"""

        for index, class_name in enumerate(CLASS_NAMES):
            report += (
                f"\n{class_name}: "
                f"{probabilities[index] * 100:.2f}%"
            )

        report += """

IMPORTANT DISCLAIMER:
This is an experimental academic AI model prediction.
It is not a medical diagnosis. Consult a qualified
ophthalmologist for clinical evaluation.
"""

        st.download_button(
            label="⬇️ Download Prediction Report",
            data=report,
            file_name="DR_VisionGuard_Report.txt",
            mime="text/plain"
        )

        # -------------------------------------------------
        # GRAD-CAM VISUALIZATION
        # -------------------------------------------------

        st.markdown("---")

        st.markdown(
            '<div class="section-title">🔥 Grad-CAM Visualization</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Grad-CAM visualizes image regions that contribute "
            "to the CNN's selected class prediction."
        )

        with st.expander(
            "View Grad-CAM Heatmap and Overlay",
            expanded=True
        ):

            try:

                heatmap_image, overlay_image, debug_info = generate_gradcam(
                    input_tensor,
                    predicted_class,
                    original_image
                )

                cam_col1, cam_col2 = st.columns(2)

                with cam_col1:
                    st.image(
                        heatmap_image,
                        caption="Grad-CAM Heatmap",
                        use_container_width=True
                    )

                with cam_col2:
                    st.image(
                        overlay_image,
                        caption="Grad-CAM Overlay",
                        use_container_width=True
                    )

                st.success(
                    "Grad-CAM visualization generated successfully."
                )

                st.caption(
                    "Bright regions indicate stronger positive model "
                    "activation for the selected class. They do not "
                    "necessarily represent retinal lesions."
                )

                # =========================================
                # GRAD-CAM TECHNICAL DIAGNOSTICS
                # =========================================

                with st.expander(
                    "Grad-CAM Technical Diagnostics",
                    expanded=True
                ):

                    st.write("Grad-CAM Debug Information")

                    st.json(debug_info)

            except Exception as gradcam_error:

                st.error(
                    "Grad-CAM visualization could not be generated."
                )

                st.code(str(gradcam_error))

                st.info(
                    "The prediction is displayed separately. "
                    "The Grad-CAM issue does not change the prediction."
                )

        # -------------------------------------------------
        # ABOUT SECTION
        # -------------------------------------------------

        st.markdown("---")

        st.markdown(
            '<div class="section-title">ℹ️ About DR VisionGuard AI</div>',
            unsafe_allow_html=True
        )

        st.write("""
        DR VisionGuard AI is an educational project that uses a
        Convolutional Neural Network (CNN) to classify retinal fundus
        images into five diabetic retinopathy categories.

        The system uses image preprocessing, CNN-based classification,
        and Grad-CAM visualization to help explain model predictions.
        """)

    except Exception as e:

        st.error("An error occurred while processing the image.")
        st.code(str(e))


# =========================================================
# 12. MEDICAL DISCLAIMER
# =========================================================

st.markdown("---")

st.warning("""
**Medical Disclaimer**

DR VisionGuard AI is an academic prototype developed for educational
and research purposes. It is not a clinically validated diagnostic
system and must not be used to make medical decisions. Always consult
a qualified ophthalmologist for eye examinations and diagnosis.
""")


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <b>DR VisionGuard AI</b>
    <p>AI-Based Diabetic Retinopathy Detection and Classification</p>
    <p>Academic Mini Project | CSE (AI & ML)</p>
</div>
""", unsafe_allow_html=True)
