from model.dataset_loading import load_data_from_local
from model.vectorizer import train_vectorizer, save_vectorizer
from model.model import encode_labels, train_svm, save_model, save_label_encoder

def main(texts=None, labels=None, intents_data=None):
    if texts is None or labels is None or intents_data is None:
        print("Loading dataset::::::")
        texts, labels, intents_data = load_data_from_local()

    print("Vectorizing texts::::")
    vectorizer, X = train_vectorizer(texts)
    save_vectorizer(vectorizer)

    print("Encoding labels::::")
    y, label_encoder = encode_labels(labels)
    save_label_encoder(label_encoder)
    
    print("Training SVM classifier::::")
    model = train_svm(X, y)
    save_model(model)

    print("\nModel training completed successfully!")

if __name__ == "__main__":
    main()
