
# Klasifikacija proizvoda po kategorijama

## Opis projekta

Cilj projekta je napraviti model mašinskog učenja koji na osnovu naziva proizvoda predviđa kojoj kategoriji proizvod pripada.

Za treniranje modela korišćen je skup podataka `products.csv`, koji sadrži više od 35.000 proizvoda.

Model koristi tekstualne karakteristike naziva proizvoda, kao i nekoliko dodatnih numeričkih karakteristika.

## Korišćene kategorije

Model klasifikuje proizvode u sledećih 10 kategorija:

- CPUs
- Digital Cameras
- Dishwashers
- Freezers
- Fridge Freezers
- Fridges
- Microwaves
- Mobile Phones
- TVs
- Washing Machines

## Obrada podataka

Pre treniranja modela urađeno je:

- uklanjanje redova bez naziva proizvoda ili kategorije
- ujednačavanje naziva kategorija
- čišćenje teksta
- pretvaranje teksta u mala slova
- uklanjanje specijalnih znakova
- uklanjanje viška razmaka

Kod čišćenja teksta brojevi su zadržani jer mogu biti važni za prepoznavanje proizvoda, na primer iPhone 7, 8kg ili 1400.

## Feature Engineering

Pored tekstualnih karakteristika dodate su i:

- dužina naziva proizvoda
- broj reči
- broj cifara
- informacija da li naziv sadrži broj
- dužina najduže reči

## TF-IDF

Za predstavljanje teksta korišćen je TF-IDF.

Korišćeni su unigrami i bigrami:

`ngram_range=(1, 2)`

Na taj način model može da koristi pojedinačne reči, ali i kombinacije dve reči.

## Testirani modeli

Testirana su tri osnovna algoritma:

1. Logistic Regression
2. Linear SVM
3. Naive Bayes

Nakon toga je testiran i Linear SVM sa dodatnim karakteristikama.

## Rezultati

| Model | Accuracy |
|---|---:|
| Linear SVM + Feature Engineering | 96.27% |
| Linear SVM | 96.05% |
| Logistic Regression | 95.56% |
| Naive Bayes | 94.34% |

Najbolji rezultat ostvario je Linear SVM sa dodatnim karakteristikama, sa accuracy rezultatom od 96.27%.

## Testiranje

Model je testiran na primerima proizvoda:

- iPhone 7 32GB → Mobile Phones
- Olympus E-M10 Mark III → Digital Cameras
- Kenwood K20MSS15 → Microwaves
- Bosch WAP28390GB → Washing Machines
- Bosch Serie 4 KGV39VL31G → Fridge Freezers
- Smeg SBS8004PO → Fridges

Većina test primera je pravilno klasifikovana. Kod proizvoda Smeg SBS8004PO model je predvideo kategoriju Fridges, dok je očekivana kategorija Fridge Freezers.

## Fajlovi projekta

- `products.csv` – skup podataka
- `train_model.py` – treniranje i evaluacija modela
- `predict_category.py` – interaktivna predikcija kategorije
- `product_category_model.pkl` – sačuvani trenirani model
- `README.md` – opis projekta

## Pokretanje projekta

Za treniranje modela potrebno je pokrenuti:

```bash
python train_model.py
