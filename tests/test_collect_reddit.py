import unittest

from src.collect_reddit import (
    CommentRecord,
    classify_thread_type,
    dedupe_records,
    normalize_comment_text,
    should_keep_comment,
)


class NormalizeCommentTextTests(unittest.TestCase):
    def test_strips_markdown_links_and_whitespace(self) -> None:
        raw = "Great read [box score](https://example.com)   with  extra\n\nspace"
        self.assertEqual(
            normalize_comment_text(raw),
            "Great read box score with extra space",
        )


class ShouldKeepCommentTests(unittest.TestCase):
    def test_rejects_deleted_removed_and_automoderator(self) -> None:
        self.assertFalse(should_keep_comment("[deleted]", "RegularUser"))
        self.assertFalse(should_keep_comment("[removed]", "RegularUser"))
        self.assertFalse(should_keep_comment("Useful enough comment text", "AutoModerator"))

    def test_rejects_short_comments(self) -> None:
        self.assertFalse(should_keep_comment("Too short", "RegularUser"))

    def test_accepts_clean_comment(self) -> None:
        self.assertTrue(should_keep_comment("This is long enough to keep.", "RegularUser"))


class DedupeRecordsTests(unittest.TestCase):
    def test_dedupes_by_normalized_text(self) -> None:
        first = CommentRecord(
            text="Spacing matters here",
            source_url="https://reddit.com/1",
            thread_title="Thread",
            thread_id="abc",
            comment_id="c1",
            score=10,
            created_utc=1.0,
            thread_type="hot",
        )
        duplicate = CommentRecord(
            text="Spacing   matters here",
            source_url="https://reddit.com/2",
            thread_title="Thread 2",
            thread_id="def",
            comment_id="c2",
            score=11,
            created_utc=2.0,
            thread_type="new",
        )
        deduped = dedupe_records([first, duplicate])
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].comment_id, "c1")


class ClassifyThreadTypeTests(unittest.TestCase):
    def test_detects_game_thread(self) -> None:
        self.assertEqual(classify_thread_type("GAME THREAD: Knicks at Celtics"), "game")

    def test_detects_post_game_thread(self) -> None:
        self.assertEqual(
            classify_thread_type("Post Game Thread: Lakers vs Nuggets"),
            "post-game",
        )

    def test_falls_back_to_source_listing(self) -> None:
        self.assertEqual(classify_thread_type("Regular discussion", "top_week"), "top_week")


if __name__ == "__main__":
    unittest.main()
