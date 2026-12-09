#!/usr/bin/env bash
# Make a release: shows all releases and the unreleased commits, asks for the
# new version, shows the release notes, and after a "y" makes the commit
# v<version> and the tag v<version>. It does not push.
#
#   ./version.sh
#   git push --atomic origin master v<version>
#
# See scripts/release.py for the checks and for the non-interactive form.
set -euo pipefail
cd "$(dirname "$0")"
exec python3 scripts/release.py "$@"
