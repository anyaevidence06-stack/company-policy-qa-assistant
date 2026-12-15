"""``python -m app`` - start the service on $PORT (default 8000)."""

import uvicorn

from app.config import Settings, load_dotenv_file


def main() -> None:
    load_dotenv_file()
    settings = Settings.from_env()
    uvicorn.run("app.main:app", host="0.0.0.0", port=settings.port, log_level=settings.log_level.lower())


if __name__ == "__main__":
    main()
