
import pandas as pd
import re
import joblib

from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 1. Učitavanje podataka
# ==========================================

df = pd.read_csv("products.csv")

df.columns = df.columns.str.strip()

print("Broj redova u početnom skupu:", len(df))


# ==========================================
# 2. Čišćenje podataka
# ==========================================

df = df.dropna(
    subset=["Product Title", "Category Label"]
)

category_mapping = {
    "fridge": "Fridge Freezers",
    "CPU": "CPUs",
    "Mobile Phone": "Mobile Phones"
}

df["Category Label"] = df["Category Label"].replace(
    category_mapping
)

print("Broj redova posle čišćenja:", len(df))
print(
    "Broj kategorija:",
    df["Category Label"].nunique()
)


# ==========================================
# 3. Čišćenje teksta
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r'[^a-z0-9\s]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    )

    return text.strip()


df["Clean Product Title"] = (
    df["Product Title"].apply(clean_text)
)


# ==========================================
# 4. Feature Engineering
# ==========================================

df["title_length"] = (
    df["Product Title"].str.len()
)

df["word_count"] = (
    df["Product Title"]
    .str.split()
    .str.len()
)

df["digit_count"] = (
    df["Product Title"].str.count(r"\d")
)

df["contains_number"] = (
    df["Product Title"]
    .str.contains(r"\d", regex=True)
    .astype(int)
)

df["max_word_length"] = (
    df["Product Title"].apply(
        lambda x: max(
            [
                len(word)
                for word in str(x).split()
            ],
            default=0
        )
    )
)


# ==========================================
# 5. Podela podataka
# ==========================================

X = df["Clean Product Title"]
y = df["Category Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. TF-IDF
# ==========================================

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(
    X_train
)

X_test_tfidf = vectorizer.transform(
    X_test
)


# ==========================================
# 7. Numeričke karakteristike
# ==========================================

numeric_features = [
    "title_length",
    "word_count",
    "digit_count",
    "contains_number",
    "max_word_length"
]

X_train_numeric = df.loc[
    X_train.index,
    numeric_features
]

X_test_numeric = df.loc[
    X_test.index,
    numeric_features
]

scaler = StandardScaler()

X_train_numeric_scaled = scaler.fit_transform(
    X_train_numeric
)

X_test_numeric_scaled = scaler.transform(
    X_test_numeric
)


# ==========================================
# 8. Kombinovanje karakteristika
# ==========================================

X_train_combined = hstack([
    X_train_tfidf,
    X_train_numeric_scaled
])

X_test_combined = hstack([
    X_test_tfidf,
    X_test_numeric_scaled
])


# ==========================================
# 9. Treniranje modela
# ==========================================

model = LinearSVC(
    random_state=42,
    max_iter=5000
)

model.fit(
    X_train_combined,
    y_train
)


# ==========================================
# 10. Evaluacija
# ==========================================

y_pred = model.predict(
    X_test_combined
)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n==========================================")
print("REZULTATI MODELA")
print("==========================================")

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred
    )
)


# ==========================================
# 11. Treniranje finalnog modela
# ==========================================

final_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_all_tfidf = final_vectorizer.fit_transform(
    df["Clean Product Title"]
)

final_scaler = StandardScaler()

X_all_numeric = final_scaler.fit_transform(
    df[numeric_features]
)

X_all_combined = hstack([
    X_all_tfidf,
    X_all_numeric
])

final_model = LinearSVC(
    random_state=42,
    max_iter=5000
)

final_model.fit(
    X_all_combined,
    df["Category Label"]
)


# ==========================================
# 12. Čuvanje modela
# ==========================================

model_data = {
    "model": final_model,
    "vectorizer": final_vectorizer,
    "scaler": final_scaler,
    "numeric_features": numeric_features
}

joblib.dump(
    model_data,
    "product_category_model.pkl"
)

print("\n==========================================")
print("MODEL JE SAČUVAN")
print("==========================================")

print(
    "Model je sačuvan kao "
    "product_category_model.pkl"
)
