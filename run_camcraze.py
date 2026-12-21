"""Entry point for PyInstaller (and `python run_camcraze.py`)."""

from camcraze.app import main

if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # PyInstaller: lets the bundle start its worker processes
    raise SystemExit(main())
