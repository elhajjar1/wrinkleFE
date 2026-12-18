"""Run the command-line interface with ``python -m wrinklefe``.

The same entry point as the ``wrinklefe`` console script, for when the
script directory is not on ``PATH``.
"""

from wrinklefe.cli import main

if __name__ == "__main__":
    main()
