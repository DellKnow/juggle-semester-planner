from ui.app import create_app, launch_options


if __name__ == "__main__":
    create_app().launch(server_name="127.0.0.1", **launch_options())
