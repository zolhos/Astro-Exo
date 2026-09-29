"""
Unittest-compatible test suite for the Astro-Exo smoke diagnostics.
"""

import sys
import os
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from astro_exo.smoke import (
    test_smoke_transforms,
    test_smoke_difference_imaging,
    test_smoke_dilution_screening,
    test_smoke_keplerian_rv,
    test_smoke_pipeline_schemas,
    run_full_diagnostics_and_smoke
)


class TestSmokeSuite(unittest.TestCase):

    def test_transforms_smoke(self):
        ok, msg = test_smoke_transforms()
        self.assertTrue(ok, msg)

    def test_difference_imaging_smoke(self):
        ok, msg = test_smoke_difference_imaging()
        self.assertTrue(ok, msg)

    def test_dilution_screening_smoke(self):
        ok, msg = test_smoke_dilution_screening()
        self.assertTrue(ok, msg)

    def test_keplerian_rv_smoke(self):
        ok, msg = test_smoke_keplerian_rv()
        self.assertTrue(ok, msg)

    def test_pipeline_schemas_smoke(self):
        ok, msg = test_smoke_pipeline_schemas()
        self.assertTrue(ok, msg)


if __name__ == "__main__":
    unittest.main()
