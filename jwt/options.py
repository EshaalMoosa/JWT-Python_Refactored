"""
jwt/options.py
--------------
Encapsulates all JWT option defaulting, merging, and extraction logic.

Design rationale
~~~~~~~~~~~~~~~~
Previously ``PyJWT`` had three option-related methods scattered across
the class (``_get_default_options``, ``_merge_options``,
``_get_sig_options``), and the constructor was responsible for both
option initialisation and JWS backend wiring — mixing two concerns.

Moving all option logic into ``JWTOptions`` gives us:

* **SRP** — ``PyJWT.__init__`` is now only responsible for wiring
  dependencies.  ``JWTOptions`` is solely responsible for option state.
* **Encapsulation (D04)** — option defaults, merging rules, and
  signature-option extraction are all traceable in one place.
* **Testability** — ``JWTOptions`` can be unit-tested independently
  without constructing a full ``PyJWT`` instance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .types import FullOptions, Options, SigOptions

#: The set of verification flags that are forced to ``False`` when
#: ``verify_signature`` is ``False``.  Centralised here so the rule is
#: defined exactly once.
_SIGNATURE_DEPENDENT_FLAGS: tuple[str, ...] = (
    "verify_exp",
    "verify_nbf",
    "verify_iat",
    "verify_aud",
    "verify_iss",
    "verify_sub",
    "verify_jti",
)


class JWTOptions:
    """
    Owns all JWT option defaulting, merging, and extraction logic.

    Instantiate once per :class:`~jwt.PyJWT` construction, passing the
    caller-supplied *options* dict (or ``None`` for defaults).

    :param options: Caller-supplied option overrides, or ``None`` to
                    use all defaults.
    """

    def __init__(self, options: Options | None = None) -> None:
        self._full: FullOptions = self._get_defaults()
        if options is not None:
            self._full = self._merge(options)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def full_options(self) -> FullOptions:
        """The fully-merged options dict."""
        return self._full

    def merge_with(self, options: Options | None) -> FullOptions:
        """
        Return a new merged ``FullOptions`` dict without mutating state.

        Used by ``PyJWT.decode_complete`` to merge per-call options with
        the instance defaults.

        :param options: Per-call option overrides, or ``None``.
        :returns: A freshly merged :class:`~jwt.types.FullOptions` dict.
        """
        if options is None:
            return self._full
        return self._merge(options)

    def sig_options(self) -> SigOptions:
        """
        Extract the subset of options relevant to the JWS signing layer.

        :returns: A :class:`~jwt.types.SigOptions` dict.
        """
        return {
            "verify_signature": self._full["verify_signature"],
            "enforce_minimum_key_length": self._full.get(
                "enforce_minimum_key_length", False
            ),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_defaults() -> FullOptions:
        """Return a fresh copy of the default options dict."""
        return {
            "verify_signature": True,
            "verify_exp": True,
            "verify_nbf": True,
            "verify_iat": True,
            "verify_aud": True,
            "verify_iss": True,
            "verify_sub": True,
            "verify_jti": True,
            "require": [],
            "strict_aud": False,
            "enforce_minimum_key_length": False,
        }

    def _merge(self, options: Options) -> FullOptions:
        """
        Merge *options* into the current defaults.

        When ``verify_signature`` is ``False``, all signature-dependent
        verification flags default to ``False`` unless explicitly
        overridden by the caller.
        """
        if not options.get("verify_signature", True):
            for flag in _SIGNATURE_DEPENDENT_FLAGS:
                options[flag] = options.get(flag, False)  # type: ignore[literal-required]
        return {**self._full, **options}