import sys

from chimera_ml.cli import app as chimera_main
from va_estimation import va_estimation_plugin


def main() -> None:
    va_estimation_plugin.register()
    chimera_main(sys.argv[1:])


if __name__ == "__main__":
    main()
