from pathlib import Path

import tomllib

import yaml

from models.llm.llm import PLUGIN_VERSION, USER_AGENT

ROOT = Path(__file__).resolve().parents[1]


def test_user_agent_matches_manifest() -> None:
    manifest = yaml.safe_load((ROOT / "manifest.yaml").read_text())
    assert PLUGIN_VERSION == manifest["version"]
    assert USER_AGENT == f"dify-sarvam-plugin/{manifest['version']}"


def test_versions_are_in_step() -> None:
    manifest = yaml.safe_load((ROOT / "manifest.yaml").read_text())
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert manifest["version"] == manifest["meta"]["version"] == PLUGIN_VERSION
    assert pyproject["project"]["version"] == PLUGIN_VERSION
