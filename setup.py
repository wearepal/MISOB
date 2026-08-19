import pathlib

from setuptools import find_packages, setup

# MISOB's own package version. Deliberately not read from carla/_version.py:
# that file is part of the vendored, MIT-licensed CARLA code (see
# THIRD_PARTY_NOTICES.md) and identifies CARLA's own version, not MISOB's.
VERSION = "0.1.0"

# The directory containing this file
HERE = pathlib.Path(__file__).parent

# The text of the README file
README = (HERE / "README.md").read_text()

setup(
    name="misob",
    version=VERSION,
    description="MISOB (MInimax SOcial Burden): an algorithmic recourse method that minimizes "
                "worst-case social burden across groups. Built on top of CARLA "
                "(https://github.com/carla-recourse/CARLA); see THIRD_PARTY_NOTICES.md.",
    long_description=README,
    long_description_content_type="text/markdown",
    url="https://github.com/wearepal/MISOB",
    author="Ainhize Barrainkua, Giovanni De Toni, Jose A. Lozano, Novi Quadrianto",
    author_email="abarrainkua@bcamath.org",
    license="Apache-2.0",
    classifiers=[
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
    ],
    packages=find_packages(exclude=("test",)),
    py_modules=["run_misob"],
    include_package_data=True,
    install_requires=[
        "protobuf",
        "lime",
        "mip",
        "numpy",
        "pandas<3",
        "pyyaml",
        "recourse==1.0.0",
        "scikit-learn",
        # "tensorflow==1.14.0",
        "torch",
        "torchvision",
        "h5py",
        "dice-ml==0.5",  # update to 0.11?
        "ipython",
        "keras",
        "xgboost",
        # "causalgraphicalmodels",
        
        # "protobuf<=3.21",
        # "lime==0.2.0.1",
        # "mip==1.12.0",
        # "numpy==1.19.4",
        # "pandas==1.1.4",
        # "recourse==1.0.0",
        # "scikit-learn==0.23.2",
        # "tensorflow==1.14.0",
        # "torch==1.7.0",
        # "torchvision==0.8.1",
        # "h5py==2.10.0",
        # "dice-ml==0.5",
        # "ipython",
        # "keras==2.3.0",
        # "xgboost==1.4.2",
        # "causalgraphicalmodels==0.0.4",
    ],
)
