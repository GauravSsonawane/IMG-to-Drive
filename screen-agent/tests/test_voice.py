import unittest

from voice import build_voice_prompt, normalize_transcript


class VoicePromptTests(unittest.TestCase):
    def test_normalize_transcript_cleans_whitespace(self):
        text = "   Hello there,   can you help me?  "
        self.assertEqual(normalize_transcript(text), "Hello there, can you help me?")

    def test_build_voice_prompt_contains_question_and_answer_instruction(self):
        prompt = build_voice_prompt("What is a Python decorator?")
        self.assertIn("What is a Python decorator?", prompt)
        self.assertIn("extract the core question", prompt.lower())
        self.assertIn("answer that question", prompt.lower())


if __name__ == "__main__":
    unittest.main()
