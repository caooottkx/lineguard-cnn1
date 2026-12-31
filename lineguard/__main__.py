"""Public entry point for the unpacked repository."""

import sys


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        from .predict import main as predict

        sys.argv[0] = "python -m lineguard predict"
        del sys.argv[1]
        predict()
    else:
        from .reproduce import main as reproduce

        sys.argv[0] = "python -m lineguard"
        reproduce()


if __name__ == "__main__":
    main()
