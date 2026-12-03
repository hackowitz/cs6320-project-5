#!/usr/bin/env python
"""Install the proj5_code package so the notebook and the tests can import it.

Ref: https://github.com/argoai/argoverse-api/blob/master/setup.py
"""

from codecs import open
from os import path

from setuptools import find_packages, setup

here = path.abspath(path.dirname(__file__))

with open(path.join(here, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='cs6320-proj5',
    version='1.0.0',
    description='CS 6320 Project 5: Scene Recognition with Deep Learning',
    long_description=long_description,
    long_description_content_type='text/markdown',
    classifiers=[
        'Intended Audience :: Education',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    keywords='computer-vision deep-learning scene-recognition',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'matplotlib',
        'numpy',
        'pillow',
        'pytest',
        'pyyaml',
        'scikit-learn',
        'torch',
        'torchvision',
    ],
)
