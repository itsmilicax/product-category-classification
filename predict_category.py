
import re
import joblib
from scipy.sparse import hstack


# Učitavanje modela
model_data = joblib.load("product_category_model.pkl")

model = model_data["model"]
vectorizer = model_data["vectorizer"]
scaler = model_data["scaler"]
numeric_features = model_data["numeric_features"]


# Čišćenje teksta
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# Predikcija kategorije
def predict_category(product_title):

    clean_product = clean_text(product_title)

    numeric_values = [[
        len(product_title),
        len(product_title.split()),
        len(re.findall(r"\d", product_title)),
        int(bool(re.search(r"\d", product_title))),
        max(
            [len(word) for word in product_title.split()],
            default=0
        )
    ]]

    product_tfidf = vectorizer.transform([clean_product])

    product_numeric = scaler.transform(numeric_values)

    product_combined = hstack([
        product_tfidf,
        product_numeric
    ])

    prediction = model.predict(product_combined)[0]

    return prediction


# Interaktivni deo
print("==========================================")
print("KLASIFIKACIJA PROIZVODA")
print("==========================================")
print("Unesite naziv proizvoda.")
print("Za izlazak unesite: exit")
print()

while True:

    product_title = input("Naziv proizvoda: ")

    if product_title.lower() == "exit":
        print("Program je završen.")
        break

    if product_title.strip() == "":
        print("Molimo unesite naziv proizvoda.")
        continue

    prediction = predict_category(product_title)

    print("Predviđena kategorija:", prediction)
    print()
