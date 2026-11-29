import json
import sys
from pathlib import Path

from scenetiq.api.app import create_app
from scenetiq.config import Settings
from scenetiq.server import build_components

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "frontend" / "openapi.json"


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    # The schema never reads the token, and the models only load on first use.
    settings = Settings.from_overrides("openapi-export", {})
    app = create_app(settings, *build_components(settings))
    # LF on every OS, so the pre-commit drift check also holds on Windows.
    out.write_text(json.dumps(app.openapi(), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
