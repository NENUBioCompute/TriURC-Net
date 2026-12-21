"""Keep the report template neutral across cohorts and input combinations."""
from pathlib import Path
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile


class WorkbookLayoutTests(unittest.TestCase):
    def test_unhighlighted_results(self):
        template = Path(__file__).resolve().parents[1] / "main_experiment" / "layout.zip"
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        with ZipFile(template) as archive:
            styles = ET.fromstring(archive.read("xl/styles.xml"))
            formats = styles.find(ns + "cellXfs")
            fonts = styles.find(ns + "fonts")
            for i in range(1, 9):
                sheet = ET.fromstring(archive.read(f"xl/worksheets/sheet{i}.xml"))
                self.assertIsNone(sheet.find(ns + "conditionalFormatting"))
                for row in sheet.iter(ns + "row"):
                    for cell in row.findall(ns + "c"):
                        key = (i, cell.get("r"))
                        fmt = formats[int(cell.get("s", "0"))]
                        self.assertEqual(fmt.get("fillId", "0"), "0", key)
                        if int(row.get("r")) >= 7:
                            font = fonts[int(fmt.get("fontId", "0"))]
                            self.assertIsNone(font.find(ns + "b"), key)
