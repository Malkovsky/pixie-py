"""Load the extension built for the highest CPU profile available here."""
from importlib import import_module
import sys

from ._cpu import backend

sys.modules[__name__] = import_module(backend, __package__)
