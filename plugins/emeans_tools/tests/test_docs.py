"""Guards the README, PRIVACY.md and icon content the Marketplace requires."""

import re
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
IS_TOOLS = PLUGIN.name == "emeans_tools"

# Placeholder icon shipped by the plugin template; the Marketplace icon check compares it with
# all whitespace removed.
TEMPLATE_ICON = re.sub(
    r"\s",
    "",
    """<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
  <path d="M20 20 V80 M20 20 H60 Q80 20 80 40 T60 60 H20"
        fill="none"
        stroke="black"
        stroke-width="5"/>
</svg>""",
)


def _read(name: str) -> str:
    # Marketplace-required files: a missing one must fail the guard, never skip it.
    path = PLUGIN / name
    assert path.is_file(), f"{name} missing from {PLUGIN.name}"
    return path.read_text(encoding="utf-8")


def _manifest_icon() -> str:
    match = re.search(r"^icon:\s*(\S+)\s*$", _read("manifest.yaml"), re.MULTILINE)
    assert match, "manifest.yaml declares no icon"
    return match.group(1)


def test_readme_has_source_link_and_attribution():
    readme = _read("README.md")
    assert "https://github.com/ogaude/emeans-dify" in readme
    assert "e-means (c) Meta" in readme


def test_readme_has_marketplace_sections():
    readme = _read("README.md")
    headings = {
        m.group(1).strip().lower() for m in re.finditer(r"^#{1,3}\s+(.+)$", readme, re.MULTILINE)
    }
    for required in ("setup", "required credentials", "connection requirements", "privacy"):
        assert required in headings, f"README lacks a '{required}' heading"
    assert "PRIVACY.md" in readme
    assert "1.9.0" in readme


def test_readme_never_calls_e_means_k_means():
    for line in _read("README.md").splitlines():
        assert not re.search(r"e-means[^.\n]{0,20}k-means|is k-means", line, re.IGNORECASE), line


def test_privacy_states_no_data_and_names_destinations():
    privacy = _read("PRIVACY.md").lower()
    assert "collects no data" in privacy
    assert "sidecar" in privacy
    assert "nothing is sent to the plugin author" in privacy
    assert "plugin author receives nothing" in privacy
    if IS_TOOLS:
        assert "embedding model" in privacy
        assert "rerank model" in privacy
    else:
        assert "embedding endpoint" in privacy
        assert "upstream rerank" in privacy


def test_icon_exists_and_is_not_the_template():
    icon = PLUGIN / "_assets" / _manifest_icon()
    assert icon.is_file()
    raw = icon.read_text(encoding="utf-8")
    assert "DIFY_MARKETPLACE_TEMPLATE_ICON_DO_NOT_USE" not in raw
    assert re.sub(r"[\s\x00]", "", raw) != TEMPLATE_ICON


def test_zh_hans_readme_ships_and_matches():
    # Marketplace convention: readme/README_<lang>.md; Dify shows it for zh_Hans users.
    zh = _read("readme/README_zh_Hans.md")
    version = re.search(r"^version:\s*(\S+)", _read("manifest.yaml"), re.MULTILINE).group(1)
    assert "https://github.com/ogaude/emeans-dify" in zh
    assert "e-means (c) Meta" in zh
    assert "PRIVACY.md" in zh and "1.9.0" in zh
    assert version in zh, "zh_Hans README lacks the current version's changelog"
    assert "k-means" not in zh.lower()
    assert re.search(r"[一-鿿]", zh), "zh_Hans README contains no Chinese text"
    assert "readme/" not in _read(".difyignore")


def test_manifest_names_the_source_repo():
    assert re.search(
        r"^repo:\s*https://github\.com/ogaude/emeans-dify\s*$", _read("manifest.yaml"), re.MULTILINE
    )
