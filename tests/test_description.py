import unittest
from unittest.mock import patch

from ebay_mcp import server


class DescriptionTextTests(unittest.TestCase):
    def test_strips_tags_scripts_and_entities(self) -> None:
        text, cut = server._description_text("<p>a&amp;b</p><script>x()</script><br>c")
        self.assertEqual((text, cut), ("a&b\nc", False))

    def test_table_cells_keep_a_separator(self) -> None:
        text, _ = server._description_text(
            "<table><tr><td>Zustand</td><td>Gebraucht</td></tr></table>"
        )
        self.assertEqual(text, "Zustand | Gebraucht")

    def test_unterminated_style_does_not_swallow_the_text(self) -> None:
        text, _ = server._description_text("<p>Hallo</p><style>.x{color:red}<p>Welt</p>")
        self.assertIn("Hallo", text)
        self.assertIn("Welt", text)

    def test_cap_includes_the_ellipsis(self) -> None:
        with patch.object(server, "DESCRIPTION_MAX_CHARS", 20):
            text, cut = server._description_text("<p>" + "x" * 100 + "</p>")
        self.assertTrue(cut)
        self.assertLessEqual(len(text), 20)
        self.assertTrue(text.endswith("…"))


if __name__ == "__main__":
    unittest.main()
