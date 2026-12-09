import unittest

from rag_store import chunk_text


class ChunkTextTests(unittest.TestCase):
    def test_short_text_stays_in_one_chunk(self):
        self.assertEqual(chunk_text("  first   sentence.  "), ["first sentence."])

    def test_long_text_is_split_with_overlap(self):
        text = " ".join(f"token{index}" for index in range(300))

        chunks = chunk_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertIn(chunks[0][-100:], chunks[1])


if __name__ == "__main__":
    unittest.main()
