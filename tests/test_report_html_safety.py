import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

from report_html_safety import HTML_ESCAPE_JS, json_for_inline_script, local_file_uri


class ReportHtmlSafetyTests(unittest.TestCase):
    def test_inline_json_cannot_close_script_and_round_trips(self):
        value = {
            "name": '</script><img src=x onerror=alert(1)> & "quoted"',
            "separators": "line\u2028separator\u2029end",
        }
        encoded = json_for_inline_script(value)
        self.assertNotIn("<", encoded)
        self.assertNotIn(">", encoded)
        self.assertNotIn("&", encoded)
        self.assertNotIn("\u2028", encoded)
        self.assertNotIn("\u2029", encoded)
        self.assertEqual(json.loads(encoded), value)

    def test_local_file_uri_percent_encodes_html_delimiters(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / 'photo "<tag>&?#.jpg'
            uri = local_file_uri(image_path)
            parsed = urlsplit(uri)
            self.assertEqual(parsed.scheme, "file")
            self.assertNotIn('"', uri)
            self.assertNotIn("<", uri)
            self.assertNotIn(">", uri)
            self.assertEqual(Path(unquote(parsed.path)), image_path.absolute())

    @unittest.skipUnless(shutil.which("node"), "Node.js is unavailable")
    def test_javascript_html_escape_handles_text_and_attribute_quotes(self):
        value = "<img src=x onerror=\"alert('x')\"> &"
        program = (
            HTML_ESCAPE_JS
            + "\nconsole.log(escapeHtml("
            + json.dumps(value)
            + "));\n"
        )
        result = subprocess.run(
            [shutil.which("node"), "-e", program],
            capture_output=True,
            check=True,
            text=True,
        )
        self.assertEqual(
            result.stdout.strip(),
            "&lt;img src=x onerror=&quot;alert(&#39;x&#39;)&quot;&gt; &amp;",
        )


if __name__ == "__main__":
    unittest.main()
