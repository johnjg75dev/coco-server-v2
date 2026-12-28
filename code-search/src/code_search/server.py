"""Run the ASGI app with the normalized reverse-proxy root path."""

from uvicorn import run

from .config import load_settings


def main() -> None:
    settings = load_settings()
    run(
        "code_search.api:app",
        host="0.0.0.0",
        port=8000,
        root_path=settings.root_path,
    )


if __name__ == "__main__":
    main()
