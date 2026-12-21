"""Przygotowuje lokalny .env i klucz API bez ujawniania sekretu."""

import os
import re
from pathlib import Path
from secrets import token_urlsafe

from dotenv import dotenv_values, set_key


def setup(root: Path) -> None:
    overrides = [value for name, value in os.environ.items() if name.lower() == "api_key"]
    if any(not value.strip() or value != value.strip() for value in overrides):
        raise ValueError(
            "API_KEY environment override must be nonblank and have no surrounding whitespace."
        )
    path = root / ".env"
    if path.is_symlink():
        raise ValueError(".env must be a regular file.")
    if not path.exists():
        template = root / ".env.example"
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
        if value != value.strip():
            raise ValueError("API_KEY must not contain surrounding whitespace.")
        # Earlier versions quoted the 43-character generated token.
        if re.fullmatch(r"[A-Za-z0-9_-]{43}", value) and re.search(
            rf"(?m)^\s*{re.escape(name)}\s*=\s*['\"]{re.escape(value)}['\"]\s*$",
            path.read_text(encoding="utf-8"),
        ):
            if os.name == "posix":
                path.chmod(0o600)
            set_key(path, name, value, quote_mode="never")
        print("API_KEY already configured in .env.")
    else:
        if os.name == "posix":
            path.chmod(0o600)
        set_key(path, name, token_urlsafe(32), quote_mode="never")
        print("API_KEY generated in .env.")
    if any(name.lower() == "api_key" for name in os.environ):
        print("API_KEY from the environment takes precedence over .env.")


if __name__ == "__main__":
    setup(Path(__file__).resolve().parents[1])
