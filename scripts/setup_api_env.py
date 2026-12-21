"""Przygotowuje lokalny .env i klucz API bez ujawniania sekretu."""

import os
from pathlib import Path
from secrets import token_urlsafe

from dotenv import set_key
from dotenv.parser import parse_stream

from asi_project.api.settings import validate_api_key


def setup(root: Path) -> None:
    overrides = [value for name, value in os.environ.items() if name.lower() == "api_key"]
    if len(overrides) > 1:
        raise ValueError("Use a single API_KEY environment override.")
    if overrides:
        try:
            validate_api_key(overrides[0])
        except ValueError:
            raise ValueError(
                "Invalid API_KEY environment override; use an unquoted ASCII token."
            ) from None
    path = root / ".env"
    if path.is_symlink():
        raise ValueError(".env must be a regular file.")
    if not path.exists():
        template = root / ".env.example"
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8"
        ) as target:
            target.write(template.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8") as source:
        bindings = list(parse_stream(source))
    if any(binding.error for binding in bindings):
        raise ValueError("Invalid .env syntax; check API_KEY and other settings before setup.")
    keys = [
        binding
        for binding in bindings
        if binding.key is not None and binding.key.lower() == "api_key"
    ]
    if len(keys) > 1:
        raise ValueError("Use a single API_KEY entry in .env.")
    binding = keys[0] if keys else None
    name = binding.key if binding else "API_KEY"
    value = binding.value if binding else None
    if value:
        validate_api_key(value)
        # dotenv strips quotes/comments; Docker env-file consumes the literal value.
        if binding.original.string.splitlines()[-1] != f"{name}={value}":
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
