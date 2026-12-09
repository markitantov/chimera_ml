import sys

from chimera_ml.cli import app as chimera_main
from oragen import plugin


def main() -> None:
    plugin.register()
    chimera_main(sys.argv[1:])


if __name__ == "__main__":
    main()
