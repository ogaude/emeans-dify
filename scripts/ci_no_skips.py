"""Fail when a JUnit XML report has no tests or any skipped test (live tests skip without env)."""

import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
tests = sum(int(s.get("tests", 0)) for s in suites)
skipped = sum(int(s.get("skipped", 0)) for s in suites)
print(f"{sys.argv[1]}: {tests} tests, {skipped} skipped")
sys.exit(0 if tests > 0 and skipped == 0 else 1)
