import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import redaction


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pdf = self.root / "source.pdf"
        self.pdf.write_bytes(b"source")
        self.out = self.root / "out"
        self.out.mkdir()

    def make_review(self, decision="redact"):
        csv_path, manifest = redaction.review_paths(self.out, self.pdf)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["DECISION", "TEXT"])
            writer.writerow([decision, "identity"])
        manifest.write_text(json.dumps({"source_sha256": redaction.source_hash(self.pdf)}))
        return csv_path

    def test_review_requires_decision_and_matching_source(self):
        self.make_review("review")
        with self.assertRaisesRegex(ValueError, "decide"):
            redaction.reviewed_drawing(self.pdf, self.out)
        self.pdf.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "does not match"):
            redaction.reviewed_drawing(self.pdf, self.out)

    def test_drawing_failure_quarantines_output(self):
        def fail(_root, _cmd):
            staged = next((self.out / "quarantine").glob("*.pdf"), None)
            self.assertIsNone(staged)
            path = Path(command_args[command_args.index("-o") + 1])
            path.write_bytes(b"unverified")
            return 1

        def command(_root, _module, *args):
            command_args.extend(args)
            return ["engine"]

        command_args = []
        with patch("redaction.engine_command", side_effect=command), patch(
            "redaction.execute", side_effect=fail
        ):
            result = redaction.apply_drawing(self.pdf, self.out / "out.pdf", self.pdf, 1)
        self.assertFalse(result)
        self.assertFalse((self.out / "out.pdf").exists())
        self.assertEqual(len(list((self.out / "quarantine").glob("*.pdf"))), 1)

    def test_drawing_success_releases_verified_bytes(self):
        def command(_root, _module, *args):
            return list(args)

        def success(_root, args):
            if "-o" in args:
                Path(args[args.index("-o") + 1]).write_bytes(b"verified")
            return 0

        with patch("redaction.engine_command", side_effect=command), patch(
            "redaction.execute", side_effect=success
        ):
            result = redaction.apply_drawing(self.pdf, self.out / "out.pdf", self.pdf, 1)
        self.assertTrue(result)
        self.assertEqual((self.out / "out.pdf").read_bytes(), b"verified")
        self.assertEqual(list((self.out / "quarantine").glob("*.pdf")), [])

    def test_specification_routes_mode_and_does_not_overwrite(self):
        calls = []

        def command(_root, _module, *args):
            return ["engine", "-m", _module, *args]

        def execute(_root, args):
            calls.append(args)
            return 0

        with patch("redaction.engine_command", side_effect=command), patch(
            "redaction.execute", side_effect=execute
        ):
            self.assertEqual(redaction.main([
                "specification", str(self.pdf), "-o", str(self.out),
                "--mode", "autonomous", "--blackout",
            ]), 0)
            (self.out / "source_redacted.pdf").write_bytes(b"existing")
            self.assertEqual(redaction.main([
                "specification", str(self.pdf), "-o", str(self.out),
            ]), 1)
        self.assertIn("autonomous", calls[0])
        self.assertIn("blackout", calls[0])
        self.assertEqual(len(calls), 1)

    def test_subprocess_import_path_points_to_bundled_sources(self):
        with patch("redaction.subprocess.run") as run:
            redaction.execute(redaction.SPEC_ROOT, ["python"])
            env = run.call_args.kwargs["env"]
        self.assertEqual(
            env["PYTHONPATH"].split(redaction.os.pathsep),
            [str(redaction.SPEC_ROOT / "src"), str(redaction.SPEC_ROOT)],
        )


class DrawingIntegrationTests(unittest.TestCase):
    def test_real_engine_releases_safe_output_and_quarantines_collateral_loss(self):
        import fitz

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, first, second, should_release in [
                ("safe", "sample.person@example.com", 400, True),
                ("collateral", "Contact: sample.person@example.com", 120, False),
            ]:
                with self.subTest(name=name):
                    source = root / f"{name}.pdf"
                    output_dir = root / f"{name}_out"
                    with fitz.open() as document:
                        page = document.new_page()
                        page.insert_text((72, 72), first)
                        page.insert_text((72, second), "STRUCTURAL DETAIL A-101")
                        document.save(source)
                    result = subprocess.run(
                        [sys.executable, str(Path(redaction.__file__)), "drawing",
                         str(source), "-o", str(output_dir)],
                        capture_output=True, text=True, check=False,
                    )
                    output = output_dir / f"{name}_redacted.pdf"
                    if should_release:
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        with fitz.open(output) as document:
                            text = document[0].get_text("text")
                        self.assertNotIn("sample.person@example.com", text)
                        self.assertIn("STRUCTURAL DETAIL A-101", text)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertFalse(output.exists())
                        self.assertTrue(list((output_dir / "quarantine").glob("*.pdf")))
                        self.assertIn("Preservation check failed", result.stderr)

    def test_real_engine_scans_and_applies_review(self):
        import fitz

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, review, output_dir = root / "input.pdf", root / "review", root / "output"
            with fitz.open() as document:
                page = document.new_page()
                page.insert_text((72, 72), "sample.person@example.com")
                page.insert_text((72, 400), "STRUCTURAL DETAIL A-101")
                document.save(source)
            base = [sys.executable, str(Path(redaction.__file__))]
            scan = subprocess.run(
                base + ["drawing-scan", str(source), "-o", str(review)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(scan.returncode, 0, scan.stdout + scan.stderr)
            csv_path = review / "input_candidates.csv"
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                columns, rows = reader.fieldnames, list(reader)
            self.assertTrue(rows)
            for row in rows:
                if row["DECISION"] == "review":
                    row["DECISION"] = "keep"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            result = subprocess.run(
                base + ["drawing", str(source), "-o", str(output_dir), "--review-dir", str(review)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((output_dir / "input_redacted.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
