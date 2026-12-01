"""Face anti-spoofing on LCC-FASD: data, models, training and evaluation.

The code reproduces ``notebooks/LCC_FASD_Colab_Training.ipynb`` as an
importable package so that it can be run from the command line and tested.
Labels: ``0 = real (bona fide)``, ``1 = spoof (attack)``.
"""

__version__ = "1.0.0"

REAL, SPOOF = 0, 1
