from setuptools import setup, find_packages
setup(
    name="monarch_rt",
    version="0.0.1",
    packages=find_packages(exclude=("tests", "tests.*")),
    package_data={"monarch_rt": ["csrc/*.cu"]},
)
