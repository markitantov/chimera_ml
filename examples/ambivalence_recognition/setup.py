"""Install the canonical inference configuration inside the package."""

from setuptools import find_namespace_packages, setup

setup(
    packages=[
        *find_namespace_packages(where="src", include=["ambivalence_recognition*"]),
        "ambivalence_recognition.configs",
    ]
)
