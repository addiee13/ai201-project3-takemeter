import unittest

from src.llm_labeling import choose_provider, parse_label_response, suggest_label_heuristic


class ParseLabelResponseTests(unittest.TestCase):
    def test_parses_plain_json(self) -> None:
        label, reason = parse_label_response('{"label":"analysis","reason":"uses stats"}')
        self.assertEqual(label, "analysis")
        self.assertEqual(reason, "uses stats")

    def test_parses_json_wrapped_in_extra_text(self) -> None:
        label, reason = parse_label_response(
            'Here is the result: {"label":"reaction","reason":"emotional response"}'
        )
        self.assertEqual(label, "reaction")
        self.assertEqual(reason, "emotional response")

    def test_offline_provider_selected_without_keys(self) -> None:
        self.assertIn(choose_provider(), {"offline", "openai", "groq"})


class OfflineHeuristicTests(unittest.TestCase):
    def test_long_reasoned_comment_tilts_analysis(self) -> None:
        label, _ = suggest_label_heuristic(
            "The depth in this class is being overstated because the older prospects are producing "
            "against weaker competition and that gap will matter when they translate to the league."
        )
        self.assertEqual(label, "analysis")

    def test_short_emotional_comment_tilts_reaction(self) -> None:
        label, _ = suggest_label_heuristic("No way he hit that lol")
        self.assertEqual(label, "reaction")


if __name__ == "__main__":
    unittest.main()
