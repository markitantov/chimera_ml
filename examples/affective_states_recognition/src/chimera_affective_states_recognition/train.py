import sys

from chimera_affective_states_recognition import affective_states_recognition_plugin
from chimera_ml.cli import app as chimera_main


def main() -> None:
    affective_states_recognition_plugin.register()
    chimera_main(sys.argv[1:])


if __name__ == "__main__":
    main()
