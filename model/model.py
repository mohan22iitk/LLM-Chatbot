from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import pickle
from typing import List, Tuple

def encode_labels(labels: List[str]) -> Tuple[List[int], LabelEncoder]:

    le = LabelEncoder()
    encoded_labels = le.fit_transform(labels)
    return encoded_labels, le


def train_svm(X, y) -> SVC:

    model = SVC(kernel='linear', probability=True)
    model.fit(X, y)
    return model


def save_model(model, path: str = "svm_model.pkl") -> None:

    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: str = "svm_model.pkl"):

    with open(path, "rb") as f:
        return pickle.load(f)

def save_label_encoder(label_encoder, path: str = "label_encoder.pkl") -> None:
    with open(path, "wb") as f:
        pickle.dump(label_encoder, f)

def load_label_encoder(path: str = "label_encoder.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)
