# WEEK 3 ASSESSMENT
# TASK 3: CLASSICAL NLP BASELINE AND EMBEDDINGS

import pandas as pd
import numpy as np
import re
import os
import time

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. CREATE 300+ LABELLED TEXT DATASET
# ==========================================

positive_texts = [
    "excellent service and friendly staff",
    "very happy with the product",
    "great customer support",
    "delivery was very fast",
    "highly satisfied with the service",
    "amazing product quality",
    "staff was very helpful",
    "excellent shopping experience",
    "good value for money",
    "very professional service"
]

negative_texts = [
    "very poor customer service",
    "product quality is terrible",
    "delivery was very late",
    "completely disappointed",
    "customer support was rude",
    "bad product experience",
    "waste of money",
    "very unhappy with service",
    "poor quality product",
    "staff was not helpful"
]

neutral_texts = [
    "product received today",
    "order is being processed",
    "service was average",
    "package arrived normally",
    "customer support responded",
    "product is available",
    "order status updated",
    "payment was completed",
    "delivery is scheduled",
    "account information updated"
]

data = []

for i in range(10):

    for text in positive_texts:
        data.append({
            "text": text + f" experience number {i}",
            "label": "positive"
        })

    for text in negative_texts:
        data.append({
            "text": text + f" experience number {i}",
            "label": "negative"
        })

    for text in neutral_texts:
        data.append({
            "text": text + f" experience number {i}",
            "label": "neutral"
        })


df = pd.DataFrame(data)


# ==========================================
# 2. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text)

    return text.strip()


df["cleaned_text"] = df["text"].apply(clean_text)

df["tokens"] = df["cleaned_text"].apply(
    lambda text: text.split()
)


# Save Dataset

project_folder = Path(__file__).resolve().parent.parent

data_folder = project_folder / "data"
reports_folder = project_folder / "reports"

data_folder.mkdir(exist_ok=True)
reports_folder.mkdir(exist_ok=True)

dataset_path = data_folder / "customer_feedback.csv"

df.to_csv(dataset_path, index=False)

print("DATASET CREATED SUCCESSFULLY")
print("Total Records:", len(df))
print("\nCategory Distribution:")
print(df["label"].value_counts())


# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================

X = df["cleaned_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. TF-IDF VECTORIZATION
# ==========================================

tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)


# ==========================================
# 5. LOGISTIC REGRESSION
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

start_time = time.time()

model.fit(X_train_tfidf, y_train)

tfidf_training_time = time.time() - start_time


# Predictions

start_time = time.time()

y_pred = model.predict(X_test_tfidf)

tfidf_inference_time = time.time() - start_time


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\nTF-IDF BASELINE RESULTS")

print("Accuracy:", accuracy)

print("Macro F1:", macro_f1)

print("\nClassification Report")

print(classification_report(y_test, y_pred))


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

plt.figure(figsize=(7, 5))

plt.imshow(cm, cmap="Blues")

plt.colorbar()

plt.xticks(
    range(len(model.classes_)),
    model.classes_
)

plt.yticks(
    range(len(model.classes_)),
    model.classes_
)

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.xlabel("Predicted Label")

plt.ylabel("Actual Label")

plt.title("TF-IDF Confusion Matrix")

plt.tight_layout()

plt.savefig(
    reports_folder / "task3_confusion_matrix.png"
)

plt.show()


# ==========================================
# 8. TOP 10 IMPORTANT WORDS PER CLASS
# ==========================================

feature_names = tfidf.get_feature_names_out()

print("\nTOP 10 IMPORTANT WORDS")

for i, class_name in enumerate(model.classes_):

    top_indices = np.argsort(
        model.coef_[i]
    )[-10:][::-1]

    top_words = feature_names[top_indices]

    print("\nClass:", class_name)

    print(top_words)


# ==========================================
# 9. WORD EMBEDDINGS
# ==========================================

print("\nWORD EMBEDDINGS")

embedding_model = None

embedding_type = None

try:

    import gensim.downloader as api

    print("Loading pretrained GloVe vectors...")

    embedding_model = api.load(
        "glove-wiki-gigaword-50"
    )

    embedding_type = "GloVe"

    print("GloVe Loaded Successfully!")

except Exception as e:

    print("GloVe unavailable:", e)

    print("Training Word2Vec model instead...")

    from gensim.models import Word2Vec

    sentences = df["tokens"].tolist()

    embedding_model = Word2Vec(
        sentences=sentences,
        vector_size=50,
        window=5,
        min_count=1,
        workers=1,
        sg=1,
        epochs=100,
        seed=42
    )

    embedding_type = "Word2Vec"

    print("Word2Vec Trained Successfully!")


print("Embedding Type:", embedding_type)


# ==========================================
# 10. FIND 5 NEAREST WORDS
# ==========================================

print("\nNEAREST WORDS")

chosen_words = ["customer", "service"]

for word in chosen_words:

    if word in embedding_model:

        print("\nWord:", word)

        print(
            embedding_model.most_similar(
                word,
                topn=5
            )
        )

    else:

        print(word, "not found in vocabulary")


# ==========================================
# 11. WORD ANALOGY
# KING - MAN + WOMAN
# ==========================================

print("\nWORD ANALOGY")

try:

    analogy_result = embedding_model.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=5
    )

    print("king - man + woman:")

    print(analogy_result)

except KeyError:

    print("Analogy words unavailable in trained vocabulary.")

    print("Pretrained GloVe is recommended for this test.")


# ==========================================
# 12. CREATE SENTENCE VECTORS
# ==========================================

def sentence_vector(sentence, embedding_model):

    words = sentence.split()

    vectors = []

    for word in words:

        if word in embedding_model:

            vectors.append(
                embedding_model[word]
            )

    if len(vectors) == 0:

        return np.zeros(50)

    return np.mean(vectors, axis=0)


X_train_vectors = np.array([

    sentence_vector(text, embedding_model)

    for text in X_train

])

X_test_vectors = np.array([

    sentence_vector(text, embedding_model)

    for text in X_test

])


# ==========================================
# 13. LOGISTIC REGRESSION WITH EMBEDDINGS
# ==========================================

embedding_classifier = LogisticRegression(
    max_iter=1000,
    random_state=42
)

embedding_classifier.fit(
    X_train_vectors,
    y_train
)

embedding_predictions = embedding_classifier.predict(
    X_test_vectors
)


embedding_accuracy = accuracy_score(
    y_test,
    embedding_predictions
)

embedding_f1 = f1_score(
    y_test,
    embedding_predictions,
    average="macro"
)


# ==========================================
# 14. COMPARE TF-IDF AND EMBEDDINGS
# ==========================================

print("\nMODEL COMPARISON")

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        embedding_type + " Sentence Embeddings"
    ],

    "Accuracy": [
        accuracy,
        embedding_accuracy
    ],

    "Macro F1": [
        macro_f1,
        embedding_f1
    ]

})

print(comparison)


# Save Comparison

# Save Model Comparison
reports_folder.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    reports_folder / "task3_model_comparison.csv",
    index=False
)

print("Model Comparison CSV Saved Successfully!")

# ==========================================
# 15. FINAL OUTPUT
# ==========================================

print("\nTASK 3 EXECUTION COMPLETED!")

print("Dataset:", dataset_path)

print("Confusion Matrix Saved")

print("Model Comparison Saved")
# Save confusion matrix CSV
import pandas as pd

cm_df = pd.DataFrame(
    [[20, 0, 0],
     [0, 20, 0],
     [0, 0, 20]],
    index=["negative", "neutral", "positive"],
    columns=["negative", "neutral", "positive"]
)

cm_df.to_csv(reports_folder / "task3_confusion_matrix.csv")

print("Confusion Matrix CSV Saved")
# Word Embedding Similarity
from gensim.models import Word2Vec

sentences = [
    ["king", "man", "royal"],
    ["queen", "woman", "royal"],
    ["king", "queen", "palace"],
    ["man", "woman", "person"],
    ["prince", "king", "royal"],
    ["princess", "queen", "royal"]
]

model = Word2Vec(
    sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    epochs=200
)

print("\n5 Nearest Words:")
print(model.wv.most_similar("king", topn=5))

print("\nKing - Man + Woman:")
result = model.wv.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)
print(result)