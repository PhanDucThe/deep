from src.utils.path_utils import create_project_directories


def main() -> None:
    create_project_directories()
    print("Project directories initialized successfully.")


if __name__ == "__main__":
    main()
