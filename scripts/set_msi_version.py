"""Select one exact MSI release for every workspace dependency and extra."""
import argparse
import os
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r'[0-9]+(?:\.[0-9]+){1,3}(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?')
PIN = re.compile(r'("model-store-interface(?:\[[^"\]]+\])?==)[^"\s]+(")')


def set_msi_version(root, version):
    if not VERSION.fullmatch(version):
        raise ValueError('MSI_VERSION must be an exact release version, for example 0.6.9')
    workspace = tomllib.loads((root / 'pyproject.toml').read_text())['tool']['uv']['workspace']['members']
    updates = []
    for member in workspace:
        path = root / member / 'pyproject.toml'
        source = path.read_text()
        updated, count = PIN.subn(lambda match: match[1] + version + match[2], source)
        if count:
            tomllib.loads(updated)
            updates.append((path, updated, count))
    if not updates:
        raise ValueError('No MSI pins found in the workspace')
    for path, updated, count in updates:
        path.write_text(updated)
        print(f'{path.relative_to(root)}: {count} MSI pins -> {version}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default=os.getenv('MSI_VERSION', ''))
    args = parser.parse_args()
    set_msi_version(ROOT, args.version.strip())
