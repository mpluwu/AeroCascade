"""``python -m cascade.dashboard``: start Streamlit on the installed app file.

Streamlit runs a script path, not a module, so this finds ``app.py`` inside the installed package;
images do not need to know where site-packages lives.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    """Hand the app's path and any extra arguments to ``streamlit run``."""
    from streamlit.web import cli

    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), *sys.argv[1:]]
    cli.main()


if __name__ == "__main__":
    main()
