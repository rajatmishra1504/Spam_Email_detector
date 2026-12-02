"""Predict spam or ham using a locally trained pipeline."""
import argparse
import joblib


def predict(model, message):
    if not isinstance(message, str) or not message.strip():
        raise ValueError('Enter a non-empty message.')
    return str(model.predict([message])[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('message')
    parser.add_argument('--model', default='artifacts/model.joblib')
    args = parser.parse_args()
    print(predict(joblib.load(args.model), args.message))
