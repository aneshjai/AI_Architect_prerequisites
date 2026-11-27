"""A small NLP baseline: TF-IDF word features plus logistic regression."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


MESSAGES = [
    ("billing", "I was charged twice for my monthly plan"),
    ("billing", "Please explain the extra fee on my invoice"),
    ("billing", "I need a refund for the duplicate payment"),
    ("billing", "The subscription renewal used the wrong card"),
    ("billing", "My receipt has an incorrect tax amount"),
    ("billing", "Cancel the plan and stop future charges"),
    ("billing", "The payment failed but money left my account"),
    ("billing", "Where can I download last month's invoice"),
    ("technical", "The desktop app crashes when I open settings"),
    ("technical", "Search results stay blank after loading"),
    ("technical", "The export button gives an error message"),
    ("technical", "My dashboard is slow and sometimes freezes"),
    ("technical", "The latest update broke file uploads"),
    ("technical", "Notifications do not appear on my device"),
    ("technical", "The page shows a timeout when I save changes"),
    ("technical", "I cannot connect the integration to our server"),
    ("access", "I forgot my password and cannot sign in"),
    ("access", "Please reset my account login credentials"),
    ("access", "The verification code never arrived"),
    ("access", "My account is locked after several attempts"),
    ("access", "I need to change the email used to log in"),
    ("access", "Single sign on rejects my work account"),
    ("access", "How do I enable two factor authentication"),
    ("access", "The invitation link says access denied"),
]


def main():
    texts = [message for _, message in MESSAGES]
    labels = [category for category, _ in MESSAGES]
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        stratify=labels,
        random_state=17,
    )

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train_texts, train_labels)
    predictions = model.predict(test_texts)

    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(test_labels, predictions, labels=["access", "billing", "technical"]))
    print("\nPer-class metrics:")
    print(classification_report(test_labels, predictions, zero_division=0))

    new_message = "The app crashes when I open my account page"
    print(f"Example: {new_message!r}")
    print(f"Predicted category: {model.predict([new_message])[0]}")
    print("Synthetic data is tiny; this result is only a pipeline demonstration.")


if __name__ == "__main__":
    main()
