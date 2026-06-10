import importlib
import platform
import sys


REQUIRED_PACKAGES = {
    "TensorFlow": "tensorflow",
    "OpenCV": "cv2",
    "NumPy": "numpy",
}


def check_python_version() -> None:
    version = sys.version_info
    print(f"Python version: {platform.python_version()}")

    if version.major != 3 or version.minor != 10:
        print("Warning: Project is designed for Python 3.10.10.")


def check_import(display_name: str, module_name: str) -> None:
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(f"{display_name}: FAILED ({exc})") from exc

    module_version = getattr(module, "__version__", "unknown")
    print(f"{display_name}: OK (version: {module_version})")


def main() -> None:
    print("Checking project environment...")
    check_python_version()

    failed_packages = []
    for display_name, module_name in REQUIRED_PACKAGES.items():
        try:
            check_import(display_name, module_name)
        except ImportError as exc:
            failed_packages.append(str(exc))
            print(str(exc))

    if failed_packages:
        print("Environment check failed. Run: pip install -r requirements.txt")
        sys.exit(1)

    print("Environment OK. TensorFlow, OpenCV, and NumPy are ready.")


if __name__ == "__main__":
    main()
