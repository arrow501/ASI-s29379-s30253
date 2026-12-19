"""Przygotowuje lokalny .env i klucz API bez ujawniania sekretu."""

import os
from pathlib import Path
from secrets import token_urlsafe

from dotenv import dotenv_values, set_key


def setup(root: Path) -> None:
    path = root / ".env"
    if path.is_symlink():
        raise ValueError(".env must be a regular file.")
    if not path.exists():
        template = root / "src/asi_project/api/.env.example"
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8"
        ) as target:
            target.write(template.read_text(encoding="utf-8"))
    keys = [
        (name, value) for name, value in dotenv_values(path).items() if name.lower() == "api_key"
    ]
    if len(keys) > 1:
        raise ValueError("Use a single API_KEY entry in .env.")
    name, value = keys[0] if keys else ("API_KEY", None)
    if value and value.strip():
        print("API_KEY already configured in .env.")
    else:
        if os.name == "posix":
            path.chmod(0o600)
        set_key(path, name, token_urlsafe(32))
        print("API_KEY generated in .env.")
    if any(name.lower() == "api_key" for name in os.environ):
        print("API_KEY from the environment takes precedence over .env.")


if __name__ == "__main__":
    setup(Path(__file__).resolve().parents[1])
