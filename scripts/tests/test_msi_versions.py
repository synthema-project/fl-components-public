"""Keep every workspace MSI extra on the same release as the client base package."""
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def test_workspace_msi_pins_agree_including_validation_extras():
    root = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    pins = []
    for member in root['tool']['uv']['workspace']['members']:
        project = tomllib.loads((ROOT / member / 'pyproject.toml').read_text())['project']
        groups = {'base': project.get('dependencies', []),
                  **project.get('optional-dependencies', {})}
        for group, dependencies in groups.items():
            for dependency in dependencies:
                match = re.fullmatch(r'model-store-interface(?:\[[^]]+\])?==(.+)', dependency)
                if match:
                    pins.append((member, group, match.group(1)))
    assert pins, 'Expected MSI dependencies in the workspace'
    assert len({version for _, _, version in pins}) == 1, f'Mismatched MSI pins: {pins}'
    assert any(group == 'aml-full' for _, group, _ in pins)
    assert any(group == 'scd-full' for _, group, _ in pins)
