"""Map the canonical inference configuration into the installed namespace."""

from setuptools import find_namespace_packages, setup

setup(
    packages=[
        *find_namespace_packages(where="src", include=["affective_states_recognition*"]),
        "affective_states_recognition.configs",
    ]
)
