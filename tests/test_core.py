import json
import tempfile
import unittest
from pathlib import Path

from gaussian_mixture.cli import main
from gaussian_mixture.core import DataValidationError, cluster_report, fit_gmm, load_values


class GaussianMixtureTests(unittest.TestCase):
    def test_fit_finds_two_ordered_centers(self):
        model, history = fit_gmm([1.0, 1.1, 0.9, 9.0, 9.1, 8.9], components=2)
        self.assertEqual(len(model), 2)
        self.assertLess(model[0].mean, 2.0)
        self.assertGreater(model[1].mean, 8.0)
        self.assertGreater(len(history), 0)

    def test_report_has_probability_assignments(self):
        report = cluster_report([1.0, 1.1, 9.0, 9.1], components=2)
        self.assertEqual(report["summary"]["observations"], 4)
        self.assertTrue(all(abs(sum(item["probabilities"]) - 1) < 1e-6 for item in report["assignments"]))

    def test_single_component_models_global_distribution(self):
        model, _ = fit_gmm([2, 4, 6, 8], components=1)
        self.assertAlmostEqual(model[0].mean, 5.0)

    def test_invalid_component_count_is_rejected(self):
        with self.assertRaises(DataValidationError):
            fit_gmm([1, 2], components=3)

    def test_cli_writes_json(self):
        root = Path(__file__).parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            self.assertEqual(main(["--data", str(root / "examples/measurements.csv"), "--components", "2", "--output", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["observations"], 14)

    def test_invalid_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("value\nnot-a-number\n", encoding="utf-8")
            with self.assertRaises(DataValidationError):
                load_values(path)


if __name__ == "__main__":
    unittest.main()
