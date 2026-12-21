"""Run the parse worker; the parent process starts it for one repository."""

import sys

from lean_explore.extract.discovery.sources.parse_worker import main

if __name__ == "__main__":
    sys.exit(main())
