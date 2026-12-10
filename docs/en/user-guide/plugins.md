# Writing a plugin

A plugin is a Python package exposing a registration function through the
`chimera_ml.plugins` entry-point group.

~~~text
my-plugin/
├── pyproject.toml
└── src/
    └── my_plugin/
        ├── __init__.py
        ├── my_plugin_plugin.py
        └── components.py
~~~

~~~toml
[project.entry-points."chimera_ml.plugins"]
my_plugin = "my_plugin.my_plugin_plugin:register"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
include = ["my_plugin*"]
~~~

~~~python
from chimera_ml.core import MODELS


def register():
    from my_plugin import components  # imports the registry decorators
~~~

Register models, datamodules, losses, metrics, callbacks, collates, loggers,
or inference steps with the corresponding registry. Accept context only when
the factory needs BuildContext metadata.

Install and inspect:

~~~bash
python -m pip install -e my-plugin
chimera-ml plugins list
chimera-ml registry list --type models
~~~

Test registration and behavior in the plugin project. Duplicate keys are
rejected; plugin load failures are warnings, so check expected keys explicitly.
