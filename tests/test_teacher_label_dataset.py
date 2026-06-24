import unittest

from src.teacher_label_dataset import build_training_dataset


class BuildTrainingDatasetTests(unittest.TestCase):
    def test_caps_majority_class_when_ratio_too_high(self) -> None:
        teacher_rows = []
        for index in range(200):
            teacher_rows.append(
                {
                    "text": f"hot take {index}",
                    "teacher_label": "hot_take",
                    "teacher_reason": "unsupported claim",
                    "label_source": "offline:codex-offline-rules",
                    "teacher_provider": "offline",
                    "teacher_model": "codex-offline-rules",
                }
            )
        for index in range(40):
            teacher_rows.append(
                {
                    "text": f"analysis {index}",
                    "teacher_label": "analysis",
                    "teacher_reason": "reasoned claim",
                    "label_source": "offline:codex-offline-rules",
                    "teacher_provider": "offline",
                    "teacher_model": "codex-offline-rules",
                }
            )
        for index in range(40):
            teacher_rows.append(
                {
                    "text": f"reaction {index}",
                    "teacher_label": "reaction",
                    "teacher_reason": "emotional response",
                    "label_source": "offline:codex-offline-rules",
                    "teacher_provider": "offline",
                    "teacher_model": "codex-offline-rules",
                }
            )

        dataset = build_training_dataset(teacher_rows, minimum_examples=220, max_ratio=0.70)
        counts = {}
        for row in dataset:
            counts[row["label"]] = counts.get(row["label"], 0) + 1

        self.assertGreaterEqual(len(dataset), 220)
        self.assertLessEqual(max(counts.values()) / len(dataset), 0.70)


if __name__ == "__main__":
    unittest.main()
