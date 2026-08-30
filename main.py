from app.main import app


def main() -> None:
    from app.main import main as app_main

    app_main()


if __name__ == "__main__":
    main()
