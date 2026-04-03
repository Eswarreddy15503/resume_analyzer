import streamlit as st
import pandas as pd
import re
import PyPDF2

# ML libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------------------------------
# Title
# -------------------------------
st.set_page_config(page_title="Resume Screening System", page_icon="📄")
st.title("📄 Resume Screening System ")
st.write("Upload/Paste resume → Predict → Download result")

# -------------------------------
# Load dataset
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("Resume.csv")
    data.columns = data.columns.str.strip().str.lower()
    return data

data = load_data()

# -------------------------------
# Detect columns
# -------------------------------
text_col, target_col = None, None

for col in data.columns:
    if "resume" in col or "text" in col:
        text_col = col
    if "category" in col or "label" in col:
        target_col = col

if text_col is None or target_col is None:
    st.error("❌ Column detection failed")
    st.stop()

X = data[text_col]
y = data[target_col]

# -------------------------------
# Clean data
# -------------------------------
df = pd.DataFrame({'resume': X, 'category': y}).dropna()
df['resume'] = df['resume'].astype(str)
df['category'] = df['category'].astype(str)

df = df.drop_duplicates()
df['category'] = df['category'].str.lower().str.strip()

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

df['resume'] = df['resume'].apply(clean_text)

# -------------------------------
# Train model (IMPROVED)
# -------------------------------
@st.cache_resource
def train_model(df):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from sklearn.ensemble import RandomForestClassifier

    # Balance dataset
    min_count = df['category'].value_counts().min()
    df_balanced = df.groupby('category').sample(n=min_count, random_state=42)

    X_bal = df_balanced['resume']
    y_bal = df_balanced['category']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_bal, y_bal, test_size=0.2, stratify=y_bal, random_state=42
    )

    # Strong vectorizer
    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=20000,
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.85,
        sublinear_tf=True
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 🔥 Better model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1
    )

    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    return model, vectorizer, acc

model, vectorizer, acc = train_model(df)

st.success(f"📊 Model Accuracy: **{round(acc*100,2)}%**")

# -------------------------------
# PDF Upload
# -------------------------------
st.subheader("📂 Upload Resume (PDF)")
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        try:
            text += page.extract_text()
        except:
            pass
    return text

# -------------------------------
# Text Input
# -------------------------------
st.subheader("✍️ Or Paste Resume Text")
input_text = st.text_area("Enter Resume Content", height=200)

# -------------------------------
# Prediction + Download
# -------------------------------
if st.button("🔍 Predict Job Role"):

    if uploaded_file is not None:
        input_text = extract_text_from_pdf(uploaded_file)

    if input_text.strip() == "":
        st.warning("⚠️ Please enter text or upload PDF")
    else:
        cleaned = clean_text(input_text)
        input_vec = vectorizer.transform([cleaned])

        # Probabilities (RF supports predict_proba)
        probs = model.predict_proba(input_vec)[0]
        classes = model.classes_

        top_indices = probs.argsort()[-3:][::-1]

        st.subheader("🎯 Top Predictions")

        results = []
        for i in top_indices:
            role = classes[i]
            prob = round(probs[i]*100, 2)
            st.write(f"{role} → {prob}%")
            results.append((role, prob))

        # -------------------------------
        # Download Result
        # -------------------------------
        result_df = pd.DataFrame(results, columns=["Role", "Confidence (%)"])

        csv = result_df.to_csv(index=False)

        st.download_button(
            label="📥 Download Prediction",
            data=csv,
            file_name="prediction_result.csv",
            mime="text/csv"
        )