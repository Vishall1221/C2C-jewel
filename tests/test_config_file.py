"""config.toml: one settings file, Vertex AI backend, jewellery thresholds."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from c2c.config import UserError, load_config

TOML = """
[gemini]
GCP_PROJECT = "demo-project"
GCP_LOCATION = "global"
GEMINI_RPM = 30

[device]
DEVICE = "mps"

[jewellery]
JEWELLERY_IMAGES = "crops+context"
JEWELLERY_MIN_PIECE_QUALITY = 0.45
JEWELLERY_GARMENT_MAX = 0.7
JEWELLERY_RECHECK = true
"""


class ConfigFileTests(unittest.TestCase):
    def load(self, text, **env):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.toml"
            path.write_text(text, encoding="utf-8")
            keep = {k: v for k, v in os.environ.items() if k in ("GCP_PROJECT", "GOOGLE_CLOUD_PROJECT", "GEMINI_BACKEND")}
            with mock.patch.dict(os.environ, {"C2C_CONFIG": str(path), **env}, clear=False):
                for k in keep:
                    os.environ.pop(k, None)
                return load_config()

    def test_sections_map_to_settings_and_vertex_is_chosen(self):
        c = self.load(TOML)
        self.assertEqual((c.gemini.backend, c.gemini.project, c.gemini.location, c.gemini.rpm),
                         ("vertex", "demo-project", "global", 30))
        self.assertEqual(c.pipeline.device, "mps")
        self.assertEqual(c.pipeline.jewellery_tuning["JEWELLERY_RECHECK"], "1")

    def test_environment_overrides_the_file(self):
        self.assertEqual(self.load(TOML, GEMINI_RPM="5").gemini.rpm, 5)

    def test_api_key_in_the_file_is_refused(self):
        with self.assertRaises(UserError):
            self.load('[gemini]\nGEMINI_API_KEY = "secret"\n')

    def test_jewellery_thresholds_reach_the_run(self):
        from c2c import verify
        from c2c.jewellery_only import BASE, configure, resolve_variant
        c = self.load(TOML)
        old = verify.GARMENT_MAX
        try:
            base = configure(c.pipeline.jewellery_tuning)
            self.assertEqual((base["images"], base["min_piece_quality"], base["recheck"]), ("crops+context", 0.45, True))
            self.assertEqual(verify.GARMENT_MAX, 0.7)
            self.assertEqual(resolve_variant("default", None, base)[1]["images"], "crops+context")
        finally:
            verify.GARMENT_MAX = old
        self.assertEqual((BASE["images"], BASE["keep"]), ("diet", "v2"))      # built-in default

    def test_vertex_client_needs_no_key(self):
        from c2c.gemini import GeminiCaller
        c = self.load(TOML)
        with mock.patch("google.genai.Client") as client:
            GeminiCaller(c.gemini)
        kw = client.call_args.kwargs
        self.assertEqual((kw["vertexai"], kw["project"], kw["location"]), (True, "demo-project", "global"))
        self.assertNotIn("api_key", kw)


if __name__ == "__main__":
    unittest.main()
