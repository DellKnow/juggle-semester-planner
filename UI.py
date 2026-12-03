from pathlib import Path

from ui.app import create_app


if __name__ == "__main__":
    css = (Path(__file__).parent / "ui" / "app.css").read_text(encoding="utf-8")
    create_app().launch(server_name="127.0.0.1", css=css)
