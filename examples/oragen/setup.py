"""Map the inference configuration and samples into the installed namespace."""

from setuptools import find_namespace_packages, setup

setup(packages=[*find_namespace_packages(where="src", include=["oragen*"]), "oragen.configs", "oragen.samples"])
