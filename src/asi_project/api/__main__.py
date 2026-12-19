"""Uruchomienie API poleceniem python -m asi_project.api z portem z konfiguracji."""

import uvicorn

from asi_project.api.app import create_app
from asi_project.api.settings import ApiSettings


def main() -> None:
    """Wczytuje ustawienia raz i przekazuje ten sam obiekt aplikacji oraz serwerowi."""
    settings = ApiSettings()
    application = create_app(settings=settings)
    uvicorn.run(application, host="0.0.0.0", port=settings.port)


if __name__ == "__main__":
    main()
