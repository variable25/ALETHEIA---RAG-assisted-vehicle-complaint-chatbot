#!/usr/bin/env bash
# Prints an argon2id hash for a new admin password (FR-ADM-01). The password is typed hidden and never stored.
# Put the printed hash into .env in single quotes: ADMIN_PASSWORD_HASH='$argon2id$...'
set -euo pipefail
docker run --rm -it python:3.12-slim sh -c '
  pip install --quiet --disable-pip-version-check argon2-cffi >/dev/null 2>&1
  python -c "
import getpass
from argon2 import PasswordHasher
first = getpass.getpass(\"New admin password: \")
second = getpass.getpass(\"Repeat it: \")
if not first or first != second:
    raise SystemExit(\"Passwords are empty or do not match.\")
print(PasswordHasher().hash(first))
"'
