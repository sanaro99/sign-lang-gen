"""Sign sources: one adapter per place Bruce's signs come from, all feeding one motion library.

See base.py for the design and library.py for the shared build. Registered adapters, best first:
"""
from .base import Finish, SignSource, Take
from .described import Described
from .studio_galt import StudioGalt
from .studio_galt_raw import StudioGaltRaw
from .three_d_lex import ThreeDLex
from .wlasl import Wlasl

REGISTRY = {s.id: s for s in (Described, StudioGalt, ThreeDLex, StudioGaltRaw, Wlasl)}
# Signs built from a description replace the video estimate they correct. Then mocap before
# video, and cleaned capture before raw takes. WLASL (non-commercial) only fills words no mocap covers.
DEFAULT_ORDER = ["described", "studio-galt", "3d-lex", "studio-galt-raw", "wlasl"]

__all__ = ["DEFAULT_ORDER", "REGISTRY", "Described", "Finish", "SignSource", "StudioGalt", "StudioGaltRaw", "Take", "ThreeDLex", "Wlasl"]
