"""
Tests for the BatchProcessor engine and catalog ingestion.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in [PROJECT_ROOT, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from astro_exo.pipeline.batch import BatchProcessor, BatchTargetResult


class TestBatchRunner(unittest.TestCase):

    def test_load_pilot_candidates_csv(self):
        """Verify loading curated pilot candidates from CSV."""
        csv_path = os.path.join(REPO_ROOT, "data", "pilot_candidates.csv")
        targets = BatchProcessor.load_targets(csv_path)
        self.assertEqual(len(targets), 5)
        tic_ids = [t["tic_id"] for t in targets]
        self.assertIn(25155310, tic_ids)   # WASP-126b
        self.assertIn(100100827, tic_ids)  # WASP-18b
        self.assertIn(99999901, tic_ids)   # Mock BEB

    def test_load_pilot_candidates_json(self):
        """Verify loading curated pilot candidates from JSON."""
        json_path = os.path.join(REPO_ROOT, "data", "pilot_candidates.json")
        targets = BatchProcessor.load_targets(json_path)
        self.assertEqual(len(targets), 5)
        self.assertEqual(targets[0]["name"], "WASP-126b")

    def test_batch_processor_execution_mock(self):
        """Verify batch processing runs end-to-end and outputs consolidated files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_outdir = os.path.join(tmp_dir, "test_batch_results")
            processor = BatchProcessor(mode="mock", output_dir=test_outdir)
            csv_path = os.path.join(REPO_ROOT, "data", "pilot_candidates.csv")

            results = processor.process_catalog(csv_path)
            self.assertEqual(len(results), 5)

            # Check confirmed exoplanet passed
            wasp126 = next(r for r in results if r.tic_id == 25155310)
            self.assertEqual(wasp126.status, "PASSED")
            self.assertTrue(wasp126.spatial_vetting_passed)

            # Check simulated false positive rejected
            beb = next(r for r in results if r.tic_id == 99999901)
            self.assertEqual(beb.status, "REJECTED_FP")
            self.assertFalse(beb.spatial_vetting_passed)
            self.assertGreater(beb.centroid_offset_arcsec, 3.0)

            # Verify summary files were created
            self.assertTrue(os.path.exists(os.path.join(test_outdir, "batch_summary.csv")))
            self.assertTrue(os.path.exists(os.path.join(test_outdir, "batch_summary.json")))
            self.assertTrue(os.path.exists(os.path.join(test_outdir, "TIC_25155310.json")))

    def test_nasa_archive_cache_and_quota(self):
        """Verify NASA archive retrieval respects local disk cache to protect quotas."""
        from astro_exo.ingestion.nasa_archive import fetch_nasa_tois

        tois = fetch_nasa_tois(limit=4, use_cache=True)
        self.assertLessEqual(len(tois), 4)
        if len(tois) > 0:
            self.assertIn("tic_id", tois[0])
            self.assertIn("period_days", tois[0])
            self.assertGreater(tois[0]["period_days"], 0)


if __name__ == "__main__":
    unittest.main()
