import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, classification_report


df = pd.read_csv("sentiment.csv")


print(df.head())



df["sentiment"] = df["sentiment"].map(
    {
        "positive":1,
        "negative":0
    }
)



X = df["text"]

y = df["sentiment"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



tfidf = TfidfVectorizer(
    stop_words="english"
)


X_train = tfidf.fit_transform(
    X_train
)


X_test = tfidf.transform(
    X_test
)



model = LogisticRegression()


model.fit(
    X_train,
    y_train
)



y_pred = model.predict(
    X_test
)


print(
    "Accuracy:",
    accuracy_score(
        y_test,
        y_pred
    )
)


print(
    classification_report(
        y_test,
        y_pred
    )
)



text = [
    "I really like this product"
]


text_vector = tfidf.transform(
    text
)


prediction = model.predict(
    text_vector
)


if prediction[0] == 1:
    print("Positive 😊")

else:
    print("Negative 😞")