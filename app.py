
import os
import textwrap

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import pandas as pd


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RetinaAI | Retinal Disease Detection",
    page_icon="👁️",
    layout="wide"
)


def render_html(content):
    st.html(content)


# =====================================================
# 2. DASHBOARD THEME
# =====================================================

render_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #26364B;
    color: #FFFFFF;
}

.stApp p, .stApp label, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: #FFFFFF;
}

[data-testid="stSidebar"] {
    background: #1D2B3E;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.hero {
    background: linear-gradient(110deg, #315879, #426F89, #65558D);
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero-label {
    color: #A8F0E4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 36px;
    font-weight: 800;
    margin: 10px 0;
}

.hero p {
    color: #FFFFFF !important;
    font-size: 16px;
    margin-bottom: 0;
}

.metric-card {
    background: #354A63;
    border: 1px solid #61758E;
    padding: 20px;
    border-radius: 16px;
    min-height: 120px;
}

.metric-label {
    color: #FFFFFF;
    font-size: 12px;
    font-weight: bold;
}

.metric-value {
    color: #78E6D4;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #FFFFFF;
    font-size: 12px;
}

.insight-card {
    background: #354A63;
    border-left: 5px solid #48D6C1;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 13px;
    color: #FFFFFF;
    line-height: 1.7;
}

.purple { border-left-color: #B9A0FF; }
.gold { border-left-color: #FFD16A; }
.pink { border-left-color: #FF9DB9; }

.section-title {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: #354A63;
    padding: 16px;
    border-radius: 13px;
    border: 1px solid #61758E;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #FFFFFF !important;
}

.stButton > button {
    background: linear-gradient(90deg, #16B6A5, #687CEB);
    color: #FFFFFF;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stButton > button:hover {
    border: 1px solid #FFFFFF;
    color: #FFFFFF;
}

[data-testid="stCaptionContainer"] {
    color: #E0E8F2;
}

hr {
    border-color: #61758E;
}

[data-testid="stFileUploader"] {
    background: #354A63;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border-radius: 10px;
}
</style>
""")


# =====================================================
# 3. MODEL CONFIGURATION
# =====================================================

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

DEVICE = torch.device("cpu")

MODEL_PATH = "models/best_vgg16.pth"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================================
# 4. LOAD TRAINED VGG16 MODEL
# =====================================================

@st.cache_resource
def load_model():

    model = models.vgg16(weights=None)

    model.classifier[6] = nn.Linear(
        model.classifier[6].in_features,
        4
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


# =====================================================
# 5. MODEL PERFORMANCE RESULTS
# =====================================================

results = pd.DataFrame({

    "Model": [
        "DenseNet121",
        "VGG16",
        "MobileNetV2",
        "ResNet18",
        "Balanced Custom CNN"
    ],

    "Test Accuracy (%)": [
        82.5, 82.3, 80.1, 76.5, 67.1
    ],

    "Macro F1-Score": [
        0.8254, 0.8238, 0.7992, 0.7642, 0.6469
    ]

})


class_report = pd.DataFrame({

    "Class": [
        "CNV",
        "DME",
        "DRUSEN",
        "NORMAL"
    ],

    "Precision": [
        0.926471, 0.798635, 0.725275, 0.886957
    ],

    "Recall": [
        0.756, 0.936, 0.792, 0.816
    ],

    "F1-Score": [
        0.832599, 0.861878, 0.757170, 0.850000
    ]

})


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("## 👁️ RetinaAI")

st.sidebar.caption(
    "Deep Learning Research Dashboard"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Project Overview",
        "Image Analysis",
        "Model Performance",
        "Insights & Conclusion"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")

st.sidebar.write("Dataset: OCT2017")
st.sidebar.write("Models evaluated: 5")
st.sidebar.write("Image categories: 4")

st.sidebar.info(
    "Educational research prototype for retinal OCT image classification."
)


# =====================================================
# 7. MAIN HEADER
# =====================================================

render_html("""
<div class="hero">

    <div class="hero-label">
        ARTIFICIAL INTELLIGENCE | MEDICAL IMAGE ANALYSIS
    </div>

    <h1>👁️ Retinal Disease Detection</h1>

    <p>
        Deep Learning Classification of Retinal OCT Images
        with Model Comparison and Grad-CAM Explainability.
    </p>

</div>
""")


# =====================================================
# 8. PROJECT OVERVIEW
# =====================================================

if page == "Project Overview":

    st.markdown("## 📊 Project Overview")

    columns = st.columns(4)

    overview_metrics = [
        ("BEST TEST ACCURACY", "82.5%", "DenseNet121"),
        ("MODELS EVALUATED", "5", "Deep learning models"),
        ("TEST IMAGES", "1,000", "Test dataset"),
        ("IMAGE CLASSES", "4", "OCT categories")
    ]

    for column, (label, value, note) in zip(
        columns, overview_metrics
    ):

        with column:

            render_html(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
            </div>
            """)

    st.write("")

    left, right = st.columns(2)

    with left:

        st.markdown("### 🎯 Project Objective")

        render_html("""
        <div class="insight-card">
            Develop deep learning models to classify retinal OCT images
            into four categories.
        </div>

        <div class="insight-card purple">
            Compare CNN and transfer-learning architectures using
            test accuracy and macro F1-score.
        </div>

        <div class="insight-card gold">
            Implement Grad-CAM to visualize image regions influencing
            model predictions.
        </div>
        """)

    with right:

        st.markdown("### 🔬 OCT Classification Categories")

        render_html("""
        <div class="insight-card">
            🔴 <b>CNV</b><br>
            Choroidal Neovascularization
        </div>

        <div class="insight-card purple">
            🟣 <b>DME</b><br>
            Diabetic Macular Edema
        </div>

        <div class="insight-card gold">
            🟡 <b>DRUSEN</b><br>
            Drusen
        </div>

        <div class="insight-card pink">
            🟢 <b>NORMAL</b><br>
            Normal retinal OCT image
        </div>
        """)

    st.divider()

    st.markdown("### 📈 Model Accuracy Comparison")

    st.bar_chart(
        results.set_index("Model")[["Test Accuracy (%)"]],
        color="#48D6C1"
    )

    st.caption(
        "Results from the recorded evaluation of 1,000 test images."
    )


# =====================================================
# 9. IMAGE ANALYSIS AND PREDICTION
# =====================================================

elif page == "Image Analysis":

    st.markdown("## 🧠 OCT Image Analysis")

    st.write(
        "Upload an original retinal OCT image to generate a prediction "
        "using the trained VGG16 model."
    )

    uploaded_file = st.file_uploader(
        "Upload OCT Image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file:

        original_image = Image.open(
            uploaded_file
        ).convert("L")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                original_image,
                caption="Original OCT Image",
                use_container_width=True
            )

        with col2:

            st.markdown("### 📋 Image Information")

            st.write(
                "Image dimensions:",
                original_image.size
            )

            st.write(
                "Image mode:",
                original_image.mode
            )

            st.write("Prediction model: VGG16")
            st.write("Input size: 224 × 224")

        if st.button(
            "✨ Analyze OCT Image",
            type="primary",
            use_container_width=True
        ):

            try:

                if not os.path.exists(MODEL_PATH):

                    st.error(
                        f"Model checkpoint not found: {MODEL_PATH}"
                    )

                    st.stop()

                model = load_model()

                input_tensor = transform(
                    original_image
                ).unsqueeze(0).to(DEVICE)

                with st.spinner("Analyzing retinal image..."):

                    with torch.no_grad():

                        output = model(input_tensor)

                        probabilities = torch.softmax(
                            output,
                            dim=1
                        )[0]

                    predicted_index = int(
                        torch.argmax(probabilities)
                    )

                    predicted_class = CLASS_NAMES[
                        predicted_index
                    ]

                    confidence = float(
                        probabilities[predicted_index]
                    ) * 100

                st.divider()

                st.markdown("### 🎯 Prediction Results")

                result1, result2, result3 = st.columns(3)

                result1.metric(
                    "Predicted Class",
                    predicted_class
                )

                result2.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                result3.metric(
                    "Model",
                    "VGG16"
                )

                st.markdown(
                    "### 📊 Class Probability Distribution"
                )

                probability_df = pd.DataFrame({

                    "Class": CLASS_NAMES,

                    "Probability (%)": [
                        float(p) * 100 for p in probabilities
                    ]

                }).set_index("Class")

                st.bar_chart(
                    probability_df,
                    color="#A78BFA"
                )

                # =====================================
                # GRAD-CAM EXPLAINABILITY
                # =====================================

                st.divider()

                st.markdown(
                    "### 🔍 Grad-CAM Explainability"
                )

                activations = []
                gradients = []

                target_layer = model.features[28]

                def forward_hook(module, inputs, output):

                    if output.requires_grad:

                        activations.clear()
                        gradients.clear()

                        activations.append(output)

                        output.register_hook(
                            lambda grad: gradients.append(grad)
                        )

                handle = target_layer.register_forward_hook(
                    forward_hook
                )

                try:

                    model.zero_grad()

                    grad_input = (
                        input_tensor.detach()
                        .clone()
                        .requires_grad_(True)
                    )

                    grad_output = model(grad_input)

                    grad_output[
                        :, predicted_index
                    ].backward()

                    if not activations or not gradients:

                        raise RuntimeError(
                            "Could not generate Grad-CAM."
                        )

                    activation = activations[0]
                    gradient = gradients[0]

                    weights = gradient.mean(
                        dim=(2, 3),
                        keepdim=True
                    )

                    cam = torch.relu(
                        (weights * activation).sum(dim=1)
                    )

                    cam = cam[0].detach().cpu().numpy()

                    cam = cv2.resize(
                        cam,
                        (224, 224)
                    )

                    cam = cam - cam.min()

                    cam = cam / (
                        cam.max() + 1e-8
                    )

                    heatmap = cv2.applyColorMap(
                        np.uint8(255 * cam),
                        cv2.COLORMAP_JET
                    )

                    heatmap = cv2.cvtColor(
                        heatmap,
                        cv2.COLOR_BGR2RGB
                    )

                    base_image = cv2.cvtColor(
                        cv2.resize(
                            np.array(original_image),
                            (224, 224)
                        ),
                        cv2.COLOR_GRAY2RGB
                    )

                    overlay = cv2.addWeighted(
                        base_image, 0.6,
                        heatmap, 0.4, 0
                    )

                    grad_col1, grad_col2 = st.columns(2)

                    with grad_col1:

                        st.image(
                            base_image,
                            caption="Original OCT Image",
                            use_container_width=True
                        )

                    with grad_col2:

                        st.image(
                            overlay,
                            caption="Grad-CAM Overlay",
                            use_container_width=True
                        )

                    st.info(
                        "Grad-CAM highlights image regions that influenced "
                        "the model prediction. It is not proof of disease "
                        "or a clinical explanation."
                    )

                finally:

                    handle.remove()

                st.warning(
                    "This is an educational research prototype, not a "
                    "medical diagnostic tool. Consult a qualified "
                    "eye-care professional for medical assessment."
                )

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )

    else:

        st.info(
            "Please upload an OCT image to begin analysis."
        )


# =====================================================
# 10. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.markdown("## 📈 Model Performance Analysis")

    best_model = results.sort_values(
        "Test Accuracy (%)",
        ascending=False
    ).iloc[0]

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Best Model",
        best_model["Model"]
    )

    m2.metric(
        "Highest Test Accuracy",
        "82.5%"
    )

    m3.metric(
        "Models Evaluated",
        "5"
    )

    st.divider()

    st.markdown("### 📋 Model Evaluation Results")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        st.markdown("### Test Accuracy")

        st.bar_chart(
            results.set_index("Model")[["Test Accuracy (%)"]],
            color="#48D6C1"
        )

    with chart2:

        st.markdown("### Macro F1-Score")

        st.bar_chart(
            results.set_index("Model")[["Macro F1-Score"]],
            color="#B9A0FF"
        )

    st.divider()

    st.markdown(
        "### 🔬 DenseNet121 Class-wise Performance"
    )

    st.caption(
        "Precision, recall and F1-score from the recorded DenseNet121 test report."
    )

    st.dataframe(
        class_report.style.format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1-Score": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        class_report.set_index("Class")[
            ["Precision", "Recall", "F1-Score"]
        ]
    )

    render_html("""
    <div class="insight-card">
        🏆 <b>Best-performing model:</b>
        DenseNet121 achieved 82.5% test accuracy
        and a macro F1-score of 0.8254.
    </div>

    <div class="insight-card purple">
        📊 <b>Close competitor:</b>
        VGG16 achieved 82.3% test accuracy
        and a macro F1-score of 0.8238.
    </div>
    """)


# =====================================================
# 11. INSIGHTS AND CONCLUSION
# =====================================================

elif page == "Insights & Conclusion":

    st.markdown("## 💡 Project Insights")

    render_html("""
    <div class="insight-card">
        🏆 <b>Best Model Performance</b><br>
        DenseNet121 achieved the highest test accuracy of 82.5%
        and macro F1-score of 0.8254.
    </div>

    <div class="insight-card purple">
        📊 <b>Model Comparison</b><br>
        VGG16 achieved 82.3% accuracy, performing very close to DenseNet121.
    </div>

    <div class="insight-card gold">
        ⚖️ <b>Class-wise Performance</b><br>
        In the DenseNet121 evaluation, DME achieved the highest recall
        of 0.936, while CNV achieved the highest precision of 0.926.
    </div>

    <div class="insight-card pink">
        🔍 <b>Model Explainability</b><br>
        Grad-CAM was implemented using VGG16 to visualize image regions
        influencing predictions.
    </div>
    """)

    st.divider()

    st.markdown("## 📌 Project Conclusion")

    st.write("""
    This project explored deep learning techniques for classifying
    retinal Optical Coherence Tomography (OCT) images into four
    categories: CNV, DME, DRUSEN and NORMAL.

    Five deep learning models were trained and evaluated using a
    test dataset of 1,000 images. DenseNet121 achieved the highest
    test accuracy of 82.5%, followed closely by VGG16 with 82.3%.

    A Streamlit application was developed to demonstrate image
    classification, prediction confidence, class probability
    visualization and Grad-CAM explainability.

    Overall, this project demonstrates the potential of deep learning
    techniques for retinal OCT image analysis through an interactive
    research application.

    However, the system is an educational prototype and has not been
    clinically validated.
    """)

    st.divider()

    st.markdown("## 🚀 Future Enhancements")

    future1, future2 = st.columns(2)

    with future1:

        render_html("""
        <div class="insight-card">
            📂 Evaluate models using larger independent OCT datasets.
        </div>

        <div class="insight-card purple">
            ⚙️ Improve class-wise model performance and generalization.
        </div>

        <div class="insight-card gold">
            🧠 Explore ensemble learning and hyperparameter tuning.
        </div>
        """)

    with future2:

        render_html("""
        <div class="insight-card pink">
            📊 Add model selection and downloadable prediction reports.
        </div>

        <div class="insight-card">
            🔍 Explore additional explainability techniques.
        </div>

        <div class="insight-card purple">
            🏥 Seek expert clinical validation before real-world application.
        </div>
        """)

    st.warning(
        "Important: This project is an educational research prototype, "
        "not a clinically validated diagnostic system. Predictions must "
        "not be used for medical decisions."
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.caption(
    "👁️ RETINAAI | Retinal Disease Detection Using Deep Learning "
    "on OCT Images | Educational AI/ML Research Project"
)




