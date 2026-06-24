import unittest

from src.suggest_labels import suggest_label_heuristic


class SuggestLabelHeuristicTests(unittest.TestCase):
    def test_marks_analysis_when_reasoning_signal_present(self) -> None:
        label, reason = suggest_label_heuristic(
            "Jokic controls the game because Denver runs everything through passing and weakside help stays frozen."
        )
        self.assertEqual(label, "analysis")
        self.assertIn("reason", reason.lower())

    def test_marks_reaction_for_emotional_event_response(self) -> None:
        label, reason = suggest_label_heuristic("No way he hit that shot. Unreal ending.")
        self.assertEqual(label, "reaction")
        self.assertIn("emotional", reason.lower())

    def test_marks_hot_take_for_bold_unsupported_claim(self) -> None:
        label, reason = suggest_label_heuristic("KD washed. Suns finished.")
        self.assertEqual(label, "hot_take")
        self.assertIn("support", reason.lower())


if __name__ == "__main__":
    unittest.main()
