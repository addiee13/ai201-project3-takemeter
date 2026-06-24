import unittest

from src.split_data import DatasetValidationError, validate_rows


class ValidateRowsTests(unittest.TestCase):
    def test_rejects_invalid_label(self) -> None:
        with self.assertRaises(DatasetValidationError):
            validate_rows(
                [
                    {"text": "long enough example", "label": "other"},
                    {"text": "another long enough example", "label": "analysis"},
                ],
                minimum_examples=2,
            )

    def test_rejects_duplicate_text(self) -> None:
        with self.assertRaises(DatasetValidationError):
            validate_rows(
                [
                    {"text": "Same text here for duplicate check", "label": "analysis"},
                    {"text": "Same text here for duplicate check", "label": "reaction"},
                ],
                minimum_examples=2,
            )

    def test_accepts_balanced_dataset(self) -> None:
        distribution = validate_rows(
            [
                {"text": "analysis sample with enough words 1", "label": "analysis"},
                {"text": "analysis sample with enough words 2", "label": "analysis"},
                {"text": "hot take sample with enough words 1", "label": "hot_take"},
                {"text": "hot take sample with enough words 2", "label": "hot_take"},
                {"text": "reaction sample with enough words 1", "label": "reaction"},
                {"text": "reaction sample with enough words 2", "label": "reaction"},
            ],
            minimum_examples=6,
        )
        self.assertEqual(distribution["analysis"], 2)
        self.assertEqual(distribution["hot_take"], 2)
        self.assertEqual(distribution["reaction"], 2)


if __name__ == "__main__":
    unittest.main()
