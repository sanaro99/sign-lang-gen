"""Sign sources: one adapter per place Bruce's signs come from, all feeding one motion library.

See base.py for the design and library.py for the shared build. Registered adapters, best first:
"""
from .base import Finish, SignSource, Take
from .studio_galt import StudioGalt
from .three_d_lex import ThreeDLex
from .wlasl import Wlasl

REGISTRY = {s.id: s for s in (StudioGalt, ThreeDLex, Wlasl)}
DEFAULT_ORDER = ["studio-galt", "3d-lex", "wlasl"]      # mocap before video; cleaner capture first

__all__ = ["DEFAULT_ORDER", "REGISTRY", "Finish", "SignSource", "StudioGalt", "Take", "ThreeDLex", "Wlasl"]
