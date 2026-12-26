#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e dashboard || { echo 'dashboard already exists'; exit 1; }
git init -q dashboard
git -C dashboard remote add upstream https://github.com/koala73/worldmonitor.git
git -C dashboard fetch --depth=1 upstream d17f231996cb2a1ff37086ac58b4e8553443659e
git -C dashboard checkout -b meridian FETCH_HEAD
gzip -dc dashboard.patch.gz | git -C dashboard apply --index
tar -xzf icons.tar.gz -C dashboard
cp -R meridian CLAUDE.md dashboard/
git -C dashboard add -f meridian CLAUDE.md public/favico
git -C dashboard diff --cached --check
