"""Allow `python -m eyecontrol` invocation."""

from eyecontrol.app import main

if __name__ == "__main__":
    raise SystemExit(main())

