"""``python -m catrina.engine`` runs the CATRINA engine command line."""
import sys

from catrina.engine.core import main

if __name__ == "__main__":
    sys.exit(main())
