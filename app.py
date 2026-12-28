
import streamlit as st
import numpy as np
import pandas as pd
import re
import html
import joblib
import nltk

from pathlib import Path
from datetime import datetime
from gensim.models import FastText
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tensorflow.keras.models import load_model


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Airline Complaint Classification",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

[data-testid="stSidebar"] {
    background-color: #101d35;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #183153;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
    margin-bottom: 25px;
}

.metric-card {
    background-color: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e5eaf1;
    box-shadow: 0 3px 10px rgba(0,0,0,0.03);
}

.section-title {
    color: #183153;
    font-size: 22px;
    font-weight: 700;
}

.result-card {
    background-color: #eef6ff;
    padding: 22px;
    border-radius: 12px;
    border-left: 5px solid #2878d0;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MODEL PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "airline_complaint_model_FastText"

ANN_PATH = MODEL_DIR / "ann_model.keras"
FASTTEXT_PATH = MODEL_DIR / "fasttext.model"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"


# =========================================================
# 4. LOAD TRAINED MODELS
# =========================================================

@st.cache_resource
def load_artifacts():

    required_files = [
        ANN_PATH,
        FASTTEXT_PATH,
        SCALER_PATH,
        ENCODER_PATH
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required model file not found: {file}"
            )

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)

    ann_model = load_model(
        str(ANN_PATH),
        compile=False
    )

    fasttext_model = FastText.load(
        str(FASTTEXT_PATH)
    )

    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    stop_words = set(stopwords.words("english"))

    # Preserve negation words
    stop_words = stop_words - {
        "no", "nor", "not", "never"
    }

    return (
        ann_model,
        fasttext_model,
        scaler,
        label_encoder,
        stop_words
    )


# =========================================================
# 5. TEXT PREPROCESSING
# =========================================================

contractions = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are"
}


def clean_text(text):

    text = html.unescape(str(text))
    text = text.lower()

    for contraction, expanded in contractions.items():
        text = text.replace(contraction, expanded)

    text = re.sub(r"\bamp\b", "and", text)

    text = re.sub(
        r"http\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(r"@\w+", " ", text)

    text = re.sub(r"\d+", " ", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_text(text, stop_words):

    cleaned = clean_text(text)

    tokens = word_tokenize(cleaned)

    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    return cleaned, tokens, filtered_tokens


# =========================================================
# 6. FASTTEXT SENTENCE VECTOR
# =========================================================

def sentence_vector(tokens, fasttext_model):

    vectors = []

    for word in tokens:

        try:
            vectors.append(
                fasttext_model.wv[word]
            )

        except KeyError:
            continue

    if len(vectors) == 0:

        return np.zeros(
            fasttext_model.vector_size
        )

    return np.mean(
        vectors,
        axis=0
    )


# =========================================================
# 7. PREDICTION FUNCTION
# =========================================================

def predict_complaint(
    complaint,
    ann_model,
    fasttext_model,
    scaler,
    label_encoder,
    stop_words
):

    cleaned, tokens, filtered_tokens = preprocess_text(
        complaint,
        stop_words
    )

    if not filtered_tokens:
        raise ValueError(
            "No meaningful words found after preprocessing."
        )

    vector = sentence_vector(
        filtered_tokens,
        fasttext_model
    )

    vector = vector.reshape(1, -1)

    scaled_vector = scaler.transform(vector)

    predictions = ann_model.predict(
        scaled_vector,
        verbose=0
    )

    probabilities = np.asarray(predictions[0])

    # Convert logits to probabilities if necessary
    if (
        np.any(probabilities < 0)
        or not np.isclose(
            np.sum(probabilities),
            1.0,
            atol=1e-3
        )
    ):

        shifted = probabilities - np.max(probabilities)

        exp_values = np.exp(shifted)

        probabilities = (
            exp_values / np.sum(exp_values)
        )

    predicted_index = np.argmax(probabilities)

    predicted_category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = probabilities[predicted_index] * 100

    categories = label_encoder.classes_

    results = pd.DataFrame({
        "Category": categories,
        "Probability": probabilities * 100
    })

    results = results.sort_values(
        by="Probability",
        ascending=False
    ).reset_index(drop=True)

    return {
        "category": predicted_category,
        "confidence": confidence,
        "probabilities": results,
        "cleaned": cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens
    }


# =========================================================
# 8. LOAD MODELS
# =========================================================

try:

    (
        ann_model,
        fasttext_model,
        scaler,
        label_encoder,
        stop_words
    ) = load_artifacts()

    models_loaded = True

except Exception as error:

    models_loaded = False

    st.error("Unable to load trained models.")

    st.exception(error)

    st.stop()


# =========================================================
# 9. SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []

if "prediction_result" not in st.session_state:

    st.session_state.prediction_result = None

if "complaint_text" not in st.session_state:

    st.session_state.complaint_text = ""


# =========================================================
# 10. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;'>✈️ Airline AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Complaint Classifier",
            "Prediction History",
            "About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### MODEL INFORMATION")

    st.write("**Embedding:** FastText")

    st.write("**Classifier:** ANN")

    st.write(
        f"**Vector Size:** {fasttext_model.vector_size}"
    )

    st.write(
        f"**Categories:** {len(label_encoder.classes_)}"
    )

    st.markdown("---")

    st.success("All models loaded successfully")

    st.markdown(
        "<p style='text-align:center;color:#cbd5e1;'>"
        "FastText + ANN<br>Complaint Classification"
        "</p>",
        unsafe_allow_html=True
    )


# =========================================================
# 11. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Airline Complaint Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Welcome to the Airline Complaint Classification System. '
        'Analyze passenger complaints using FastText and ANN.'
        '</div>',
        unsafe_allow_html=True
    )

    total_predictions = len(
        st.session_state.prediction_history
    )

    categories_count = len(
        label_encoder.classes_
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        total_predictions
    )

    col2.metric(
        "Complaint Categories",
        categories_count
    )

    col3.metric(
        "Embedding Dimension",
        fasttext_model.vector_size
    )

    col4.metric(
        "Vocabulary Size",
        len(fasttext_model.wv)
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        This application classifies airline passenger complaints
        into five different categories using a combination of
        FastText word embeddings and an Artificial Neural Network.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Model Architecture")

        st.markdown("""
        **Text Processing**

        - Text cleaning
        - Contraction expansion
        - Tokenization
        - Stopword removal

        **FastText**

        - Word embeddings
        - 100-dimensional vectors
        - Sentence vector generation

        **Artificial Neural Network**

        - Dense layer: 128 neurons
        - Batch Normalization
        - Dropout
        - Dense layer: 64 neurons
        - Dropout
        - Output layer: 5 classes
        """)

    with col2:

        st.markdown("### Complaint Categories")

        for category in label_encoder.classes_:

            st.info(f"✈️ {category}")

    st.markdown("---")

    st.markdown("### Recent Predictions")

    if st.session_state.prediction_history:

        recent = pd.DataFrame(
            st.session_state.prediction_history[-5:]
        )

        st.dataframe(
            recent.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No predictions yet. Visit Complaint Classifier "
            "to make your first prediction."
        )


# =========================================================
# 12. COMPLAINT CLASSIFIER
# =========================================================

elif page == "Complaint Classifier":

    st.markdown(
        '<div class="main-title">Complaint Classifier</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter a passenger complaint and let the AI model '
        'predict its category.'
        '</div>',
        unsafe_allow_html=True
    )

    sample_complaints = {

        "Flight delay":
        "My flight was delayed for several hours and nobody informed us.",

        "Lost luggage":
        "The airline lost my luggage and I cannot find it.",

        "Customer service":
        "Customer support never responds to my refund requests.",

        "Flight cancellation":
        "My flight was cancelled without any prior notification.",

        "Bad flight experience":
        "The seats were uncomfortable and the cabin was dirty."

    }

    sample_choice = st.selectbox(
        "Try a sample complaint",
        [
            "Choose a sample complaint"
        ] + list(sample_complaints.keys())
    )

    if st.button(
        "Load Sample",
        use_container_width=False
    ):

        if sample_choice != "Choose a sample complaint":

            st.session_state.complaint_text = (
                sample_complaints[sample_choice]
            )

            st.session_state.prediction_result = None

            st.rerun()

    complaint = st.text_area(
        "Enter your airline complaint",
        key="complaint_text",
        height=160,
        placeholder=(
            "Example: My flight was delayed by five hours "
            "and the airline did not provide any updates."
        )
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        classify_button = st.button(
            "🔍 Classify Complaint",
            type="primary",
            use_container_width=True
        )

    with col2:

        clear_button = st.button(
            "🗑️ Clear",
            use_container_width=True
        )

    if clear_button:

        st.session_state.complaint_text = ""

        st.session_state.prediction_result = None

        st.rerun()

    if classify_button:

        if not complaint.strip():

            st.warning(
                "Please enter a complaint before classification."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing complaint..."
                ):

                    result = predict_complaint(
                        complaint,
                        ann_model,
                        fasttext_model,
                        scaler,
                        label_encoder,
                        stop_words
                    )

                    st.session_state.prediction_result = result

                    history_entry = {
                        "Complaint": complaint,
                        "Predicted Category": result["category"],
                        "Confidence": round(
                            result["confidence"], 2
                        ),
                        "Date & Time": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        )
                    }

                    st.session_state.prediction_history.append(
                        history_entry
                    )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    # DISPLAY PREDICTION RESULT

    result = st.session_state.prediction_result

    if result is not None:

        st.markdown("---")

        st.markdown("## Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                f"""
                <div class="result-card">
                    <h4>Predicted Complaint Category</h4>
                    <h2>{result['category']}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.metric(
                "Prediction Confidence",
                f"{result['confidence']:.2f}%"
            )

        st.markdown("### Category Probability Distribution")

        chart_data = result["probabilities"].set_index(
            "Category"
        )

        st.bar_chart(
            chart_data["Probability"],
            horizontal=True
        )

        st.markdown("### Top 3 Predictions")

        st.dataframe(
            result["probabilities"].head(3).style.format({
                "Probability": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        with st.expander(
            "View Text Preprocessing Details"
        ):

            st.write("**Original Complaint**")

            st.write(complaint)

            st.write("**Cleaned Text**")

            st.write(result["cleaned"])

            st.write("**Tokens**")

            st.write(result["tokens"])

            st.write("**Tokens After Stopword Removal**")

            st.write(result["filtered_tokens"])


# =========================================================
# 13. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    st.markdown(
        '<div class="main-title">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Review and analyze your previous complaint predictions.'
        '</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Predictions",
                len(history_df)
            )

        with col2:

            st.metric(
                "Unique Categories Predicted",
                history_df["Predicted Category"].nunique()
            )

        st.markdown("---")

        st.markdown("### Prediction Records")

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Prediction Category Distribution")

        category_counts = (
            history_df["Predicted Category"]
            .value_counts()
            .reindex(
                label_encoder.classes_,
                fill_value=0
            )
        )

        st.bar_chart(category_counts)

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction History",
            data=csv_data,
            file_name="airline_prediction_history.csv",
            mime="text/csv"
        )

        if st.button(
            "Clear Prediction History",
            type="secondary"
        ):

            st.session_state.prediction_history = []

            st.session_state.prediction_result = None

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Classify some complaints first."
        )


# =========================================================
# 14. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Understanding the Airline Complaint Classification '
        'system and its underlying technologies.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Project Objective")

    st.write(
        """
        The objective of this project is to automatically
        classify airline passenger complaints into meaningful
        categories using Natural Language Processing and
        Artificial Neural Networks.

        This system helps organize customer complaints and
        identify the nature of passenger issues.
        """
    )

    st.markdown("---")

    st.markdown("## Technologies Used")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "NLTK",
            "FastText",
            "Artificial Neural Network",
            "TensorFlow / Keras",
            "Scikit-learn",
            "Streamlit"
        ],
        "Purpose": [
            "Programming language",
            "Text preprocessing",
            "Word embeddings",
            "Complaint classification",
            "Deep learning framework",
            "Feature scaling and label encoding",
            "Interactive web application"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.markdown("## Project Workflow")

    st.markdown("""
    **Step 1: Input**

    Passenger submits a complaint.

    **Step 2: Text Preprocessing**

    Text cleaning, contraction expansion, tokenization
    and stopword removal.

    **Step 3: FastText Embeddings**

    Convert words into 100-dimensional numerical vectors
    and generate a sentence representation.

    **Step 4: Feature Scaling**

    Transform the sentence vector using the trained scaler.

    **Step 5: ANN Classification**

    The trained ANN predicts the complaint category.

    **Step 6: Output**

    Display the predicted category, confidence and
    category probability distribution.
    """)

    st.markdown("---")

    st.markdown("## Classification Categories")

    for category in label_encoder.classes_:

        st.info(category)

    st.markdown("---")

    st.markdown("## Model Architecture")

    st.code("""
Input Layer: 100 features

Dense Layer: 128 neurons (ReLU)

Batch Normalization

Dropout: 0.3

Dense Layer: 64 neurons (ReLU)

Dropout: 0.2

Output Layer: 5 neurons (Softmax)
    """)

    st.markdown("---")

    st.markdown("## Project Summary")

    st.write("""
    **Project Name:** Airline Complaint Classification

    **Embedding Technique:** FastText

    **Classification Model:** Artificial Neural Network

    **Application:** Streamlit

    **Task:** Multi-class Text Classification
    """)


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Airline Complaint Classification | FastText + ANN
        <br>
        Built using Python, NLP, TensorFlow and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
