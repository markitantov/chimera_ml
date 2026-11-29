import sys

from chimera_ml.cli import app as chimera_main
from chimera_oragen import oragen_plugin


def main() -> None:
    oragen_plugin.register()
    chimera_main(sys.argv[1:])


if __name__ == "__main__":
    main()
