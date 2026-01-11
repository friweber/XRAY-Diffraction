from setuptools import setup, find_packages

setup(
    name="xray_diffraction",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "torch>=1.10.0",
        "matplotlib"
    ],
    author="Scientific User",
    description="A library for simulating X-ray diffraction Reciprocal Space Maps (RSM) for strained lattices.",
)
