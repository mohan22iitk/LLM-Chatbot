def predict_intent(user_input, vectorizer, model, label_encoder):
    X = vectorizer.transform([user_input.lower()])
    predicted = model.predict(X)
    return label_encoder.inverse_transform(predicted)[0]
