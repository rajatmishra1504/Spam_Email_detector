import json
import tempfile
import unittest
from pathlib import Path
import joblib
import pandas as pd
from train import load_data, train
from predict import predict


class SpamTests(unittest.TestCase):
    def test_training_and_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = [('ham', f'family dinner meeting schedule {i}') for i in range(20)]
            rows += [('spam', f'win cash prize claim reward {i}') for i in range(20)]
            rows += [('ham', ' FAMILY DINNER MEETING SCHEDULE 1 '), ('spam', ''),
                     ('ham', 'conflict'), ('spam', 'conflict')]
            path = folder / 'data.csv'
            pd.DataFrame(rows, columns=['Category', 'Message']).to_csv(path, index=False)
            data = load_data(path)
            self.assertEqual(len(data), 40)
            metrics = train(data, folder)
            self.assertEqual(metrics['test_rows'], 8)
            self.assertEqual(sum(map(sum, metrics['confusion_matrix'])), 8)
            self.assertEqual(metrics, json.loads((folder / 'metrics.json').read_text()))
            model = joblib.load(folder / 'model.joblib')
            self.assertEqual(predict(model, 'family dinner meeting'), 'ham')
            self.assertEqual(predict(model, 'win cash prize reward'), 'spam')
            with self.assertRaises(ValueError):
                predict(model, '   ')

    def test_invalid_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'invalid.csv'
            pd.DataFrame({'wrong': ['x']}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_data(path)


if __name__ == '__main__':
    unittest.main()
