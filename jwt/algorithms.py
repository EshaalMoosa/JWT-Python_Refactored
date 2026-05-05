"""
jwt/algorithms.py
-----------------
Cryptographic algorithm implementations for PyJWT.

Design rationale
~~~~~~~~~~~~~~~~
Two SOLID improvements over the original:

**Interface-Segregation Principle**
    The original ``Algorithm`` ABC declared ``to_jwk`` / ``from_jwk`` as
    abstract methods, forcing ``NoneAlgorithm`` to raise
    ``NotImplementedError`` for both — a textbook ISP violation.
    JWK serialisation is now separated into ``JWKSerializable`` (imported
    from ``jwt.interfaces``).  Algorithms that support JWK inherit both
    ``Algorithm`` and ``JWKSerializable``; ``NoneAlgorithm`` inherits only
    ``Algorithm``.

**Open-Closed Principle** (ECAlgorithm and OKPAlgorithm)
    Repetitive ``if/elif`` curve chains have been replaced by class-level
    lookup tables (``_CURVE_MAP``).  Adding a new curve requires a single
    dict entry rather than modifying branching logic.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NoReturn,
    Union,
    cast,
    get_args,
    overload,
)

from .exceptions import InvalidKeyError
from .interfaces import JWKSerializable
from .types import HashlibHash, JWKDict
from .utils import (
    base64url_decode,
    base64url_encode,
    der_to_raw_signature,
    force_bytes,
    from_base64url_uint,
    is_pem_format,
    is_ssh_key,
    raw_to_der_signature,
    to_base64url_uint,
)

try:
    from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.asymmetric.ec import (
        ECDSA,
        SECP256K1,
        SECP256R1,
        SECP384R1,
        SECP521R1,
        EllipticCurve,
        EllipticCurvePrivateKey,
        EllipticCurvePrivateNumbers,
        EllipticCurvePublicKey,
        EllipticCurvePublicNumbers,
    )
    from cryptography.hazmat.primitives.asymmetric.ed448 import (
        Ed448PrivateKey,
        Ed448PublicKey,
    )
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    from cryptography.hazmat.primitives.asymmetric.rsa import (
        RSAPrivateKey,
        RSAPrivateNumbers,
        RSAPublicKey,
        RSAPublicNumbers,
        rsa_crt_dmp1,
        rsa_crt_dmq1,
        rsa_crt_iqmp,
        rsa_recover_prime_factors,
    )
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
        load_pem_private_key,
        load_pem_public_key,
        load_ssh_public_key,
    )

    if sys.version_info >= (3, 10):
        from typing import TypeAlias
    else:
        from typing_extensions import TypeAlias

    AllowedRSAKeys: TypeAlias = Union[RSAPrivateKey, RSAPublicKey]
    AllowedECKeys: TypeAlias = Union[EllipticCurvePrivateKey, EllipticCurvePublicKey]
    AllowedOKPKeys: TypeAlias = Union[
        Ed25519PrivateKey, Ed25519PublicKey, Ed448PrivateKey, Ed448PublicKey
    ]
    AllowedKeys: TypeAlias = Union[AllowedRSAKeys, AllowedECKeys, AllowedOKPKeys]
    #: Type alias for allowed ``cryptography`` private keys
    AllowedPrivateKeys: TypeAlias = Union[
        RSAPrivateKey, EllipticCurvePrivateKey, Ed25519PrivateKey, Ed448PrivateKey
    ]
    #: Type alias for allowed ``cryptography`` public keys
    AllowedPublicKeys: TypeAlias = Union[
        RSAPublicKey, EllipticCurvePublicKey, Ed25519PublicKey, Ed448PublicKey
    ]

    if TYPE_CHECKING or bool(os.getenv("SPHINX_BUILD", "")):
        from cryptography.hazmat.primitives.asymmetric.types import (
            PrivateKeyTypes,
            PublicKeyTypes,
        )

    has_crypto = True
except ModuleNotFoundError:
    if sys.version_info >= (3, 11):
        from typing import Never
    else:
        from typing_extensions import Never

    AllowedRSAKeys = Never  # type: ignore[misc]
    AllowedECKeys = Never  # type: ignore[misc]
    AllowedOKPKeys = Never  # type: ignore[misc]
    AllowedKeys = Never  # type: ignore[misc]
    AllowedPrivateKeys = Never  # type: ignore[misc]
    AllowedPublicKeys = Never  # type: ignore[misc]
    has_crypto = False


requires_cryptography = {
    "RS256", "RS384", "RS512",
    "ES256", "ES256K", "ES384", "ES521", "ES512",
    "PS256", "PS384", "PS512",
    "EdDSA",
}


def get_default_algorithms() -> dict[str, Algorithm]:
    """Return the algorithms implemented by the library."""
    default_algorithms: dict[str, Algorithm] = {
        "none": NoneAlgorithm(),
        "HS256": HMACAlgorithm(HMACAlgorithm.SHA256),
        "HS384": HMACAlgorithm(HMACAlgorithm.SHA384),
        "HS512": HMACAlgorithm(HMACAlgorithm.SHA512),
    }

    if has_crypto:
        default_algorithms.update(
            {
                "RS256": RSAAlgorithm(RSAAlgorithm.SHA256),
                "RS384": RSAAlgorithm(RSAAlgorithm.SHA384),
                "RS512": RSAAlgorithm(RSAAlgorithm.SHA512),
                "ES256": ECAlgorithm(ECAlgorithm.SHA256, SECP256R1),
                "ES256K": ECAlgorithm(ECAlgorithm.SHA256, SECP256K1),
                "ES384": ECAlgorithm(ECAlgorithm.SHA384, SECP384R1),
                "ES521": ECAlgorithm(ECAlgorithm.SHA512, SECP521R1),
                "ES512": ECAlgorithm(ECAlgorithm.SHA512, SECP521R1),  # compat #219
                "PS256": RSAPSSAlgorithm(RSAPSSAlgorithm.SHA256),
                "PS384": RSAPSSAlgorithm(RSAPSSAlgorithm.SHA384),
                "PS512": RSAPSSAlgorithm(RSAPSSAlgorithm.SHA512),
                "EdDSA": OKPAlgorithm(),
            }
        )

    return default_algorithms


# ---------------------------------------------------------------------------
# Core abstract base — signing only (ISP: no JWK methods here)
# ---------------------------------------------------------------------------

class Algorithm(ABC):
    """
    Interface for an algorithm used to sign and verify JWT tokens.

    **ISP note**: JWK serialisation has been moved to the separate
    :class:`~jwt.interfaces.JWKSerializable` mixin so that algorithms
    which cannot meaningfully produce JWKs (e.g. ``NoneAlgorithm``) are
    not forced by the ABC to implement those methods.
    """

    _crypto_key_types: tuple[type[AllowedKeys], ...] | None = None

    def compute_hash_digest(self, bytestr: bytes) -> bytes:
        """Compute a hash digest using this algorithm's hash function."""
        hash_alg = getattr(self, "hash_alg", None)
        if hash_alg is None:
            raise NotImplementedError

        if (
            has_crypto
            and isinstance(hash_alg, type)
            and issubclass(hash_alg, hashes.HashAlgorithm)
        ):
            digest = hashes.Hash(hash_alg(), backend=default_backend())
            digest.update(bytestr)
            return bytes(digest.finalize())
        return bytes(hash_alg(bytestr).digest())

    def check_crypto_key_type(self, key: PublicKeyTypes | PrivateKeyTypes) -> None:
        """Verify the key belongs to the correct cryptographic family."""
        if not has_crypto or self._crypto_key_types is None:
            raise ValueError(
                "This method requires the cryptography library, and should "
                "only be used by cryptography-based algorithms."
            )
        if not isinstance(key, self._crypto_key_types):
            valid_classes = (cls.__name__ for cls in self._crypto_key_types)
            actual_class = key.__class__.__name__
            self_class = self.__class__.__name__
            raise InvalidKeyError(
                f"Expected one of {valid_classes}, got: {actual_class}. "
                f"Invalid Key type for {self_class}"
            )

    @abstractmethod
    def prepare_key(self, key: Any) -> Any:
        """Validate and normalise *key* for use with sign() / verify()."""

    @abstractmethod
    def sign(self, msg: bytes, key: Any) -> bytes:
        """Return a digital signature for *msg* using *key*."""

    @abstractmethod
    def verify(self, msg: bytes, key: Any, sig: bytes) -> bool:
        """Return ``True`` iff *sig* is a valid signature of *msg* under *key*."""

    def check_key_length(self, key: Any) -> str | None:
        """Return a warning string if the key is too short, else ``None``."""
        return None


# ---------------------------------------------------------------------------
# NoneAlgorithm — inherits Algorithm only (no JWK support)
# ---------------------------------------------------------------------------

class NoneAlgorithm(Algorithm):
    """
    Placeholder used when no signing or verification is required.

    Does **not** inherit :class:`~jwt.interfaces.JWKSerializable` because
    ``alg=none`` has no meaningful key to serialise — satisfying ISP.

    ``to_jwk`` and ``from_jwk`` are kept as concrete methods raising
    ``NotImplementedError`` to preserve the existing public API that the
    test suite depends on.
    """

    def prepare_key(self, key: str | None) -> None:
        if key == "":
            key = None
        if key is not None:
            raise InvalidKeyError('When alg = "none", key value must be None.')
        return key

    def sign(self, msg: bytes, key: None) -> bytes:
        return b""

    def verify(self, msg: bytes, key: None, sig: bytes) -> bool:
        return False

    @staticmethod
    def to_jwk(key_obj: Any, as_dict: bool = False) -> NoReturn:
        raise NotImplementedError()

    @staticmethod
    def from_jwk(jwk: str | JWKDict) -> NoReturn:
        raise NotImplementedError()


# ---------------------------------------------------------------------------
# HMACAlgorithm — inherits Algorithm + JWKSerializable
# ---------------------------------------------------------------------------

class HMACAlgorithm(Algorithm, JWKSerializable):
    """
    Signs and verifies using HMAC and the specified hash function.
    """

    SHA256: ClassVar[HashlibHash] = hashlib.sha256
    SHA384: ClassVar[HashlibHash] = hashlib.sha384
    SHA512: ClassVar[HashlibHash] = hashlib.sha512

    def __init__(self, hash_alg: HashlibHash) -> None:
        self.hash_alg = hash_alg

    def prepare_key(self, key: str | bytes) -> bytes:
        key_bytes = force_bytes(key)
        if is_pem_format(key_bytes) or is_ssh_key(key_bytes):
            raise InvalidKeyError(
                "The specified key is an asymmetric key or x509 certificate and"
                " should not be used as an HMAC secret."
            )
        return key_bytes

    @overload
    @staticmethod
    def to_jwk(key_obj: str | bytes, as_dict: Literal[True]) -> JWKDict: ...

    @overload
    @staticmethod
    def to_jwk(key_obj: str | bytes, as_dict: Literal[False] = False) -> str: ...

    @staticmethod
    def to_jwk(key_obj: str | bytes, as_dict: bool = False) -> JWKDict | str:
        jwk = {
            "k": base64url_encode(force_bytes(key_obj)).decode(),
            "kty": "oct",
        }
        return jwk if as_dict else json.dumps(jwk)

    @staticmethod
    def from_jwk(jwk: str | JWKDict) -> bytes:
        try:
            obj: JWKDict = json.loads(jwk) if isinstance(jwk, str) else jwk
            if not isinstance(obj, dict):
                raise ValueError
        except ValueError:
            raise InvalidKeyError("Key is not valid JSON") from None

        if obj.get("kty") != "oct":
            raise InvalidKeyError("Not an HMAC key")
        return base64url_decode(obj["k"])

    def check_key_length(self, key: bytes) -> str | None:
        min_length = self.hash_alg().digest_size
        if len(key) < min_length:
            return (
                f"The HMAC key is {len(key)} bytes long, which is below "
                f"the minimum recommended length of {min_length} bytes for "
                f"{self.hash_alg().name.upper()}. "
                f"See RFC 7518 Section 3.2."
            )
        return None

    def sign(self, msg: bytes, key: bytes) -> bytes:
        return hmac.new(key, msg, self.hash_alg).digest()

    def verify(self, msg: bytes, key: bytes, sig: bytes) -> bool:
        return hmac.compare_digest(sig, self.sign(msg, key))


if has_crypto:

    # -----------------------------------------------------------------------
    # RSAAlgorithm — inherits Algorithm + JWKSerializable
    # -----------------------------------------------------------------------

    class RSAAlgorithm(Algorithm, JWKSerializable):
        """
        Signs and verifies using RSASSA-PKCS-v1_5 and the specified hash.
        """

        SHA256: ClassVar[type[hashes.HashAlgorithm]] = hashes.SHA256
        SHA384: ClassVar[type[hashes.HashAlgorithm]] = hashes.SHA384
        SHA512: ClassVar[type[hashes.HashAlgorithm]] = hashes.SHA512

        _crypto_key_types = cast(
            tuple[type[AllowedKeys], ...],
            get_args(Union[RSAPrivateKey, RSAPublicKey]),
        )
        _MIN_KEY_SIZE: ClassVar[int] = 2048

        def __init__(self, hash_alg: type[hashes.HashAlgorithm]) -> None:
            self.hash_alg = hash_alg

        def check_key_length(self, key: AllowedRSAKeys) -> str | None:
            if key.key_size < self._MIN_KEY_SIZE:
                return (
                    f"The RSA key is {key.key_size} bits long, which is below "
                    f"the minimum recommended size of {self._MIN_KEY_SIZE} bits. "
                    f"See NIST SP 800-131A."
                )
            return None

        def prepare_key(self, key: AllowedRSAKeys | str | bytes) -> AllowedRSAKeys:
            if isinstance(key, self._crypto_key_types):
                return cast(AllowedRSAKeys, key)

            if not isinstance(key, (bytes, str)):
                raise TypeError("Expecting a PEM-formatted key.")

            key_bytes = force_bytes(key)
            try:
                if key_bytes.startswith(b"ssh-rsa"):
                    public_key: PublicKeyTypes = load_ssh_public_key(key_bytes)
                    self.check_crypto_key_type(public_key)
                    return cast(RSAPublicKey, public_key)
                private_key: PrivateKeyTypes = load_pem_private_key(
                    key_bytes, password=None
                )
                self.check_crypto_key_type(private_key)
                return cast(RSAPrivateKey, private_key)
            except ValueError:
                try:
                    public_key = load_pem_public_key(key_bytes)
                    self.check_crypto_key_type(public_key)
                    return cast(RSAPublicKey, public_key)
                except (ValueError, UnsupportedAlgorithm):
                    raise InvalidKeyError(
                        "Could not parse the provided public key."
                    ) from None

        @overload
        @staticmethod
        def to_jwk(key_obj: AllowedRSAKeys, as_dict: Literal[True]) -> JWKDict: ...

        @overload
        @staticmethod
        def to_jwk(
            key_obj: AllowedRSAKeys, as_dict: Literal[False] = False
        ) -> str: ...

        @staticmethod
        def to_jwk(key_obj: AllowedRSAKeys, as_dict: bool = False) -> JWKDict | str:
            obj: dict[str, Any] | None = None

            if hasattr(key_obj, "private_numbers"):
                numbers = key_obj.private_numbers()
                obj = {
                    "kty": "RSA",
                    "key_ops": ["sign"],
                    "n": to_base64url_uint(numbers.public_numbers.n).decode(),
                    "e": to_base64url_uint(numbers.public_numbers.e).decode(),
                    "d": to_base64url_uint(numbers.d).decode(),
                    "p": to_base64url_uint(numbers.p).decode(),
                    "q": to_base64url_uint(numbers.q).decode(),
                    "dp": to_base64url_uint(numbers.dmp1).decode(),
                    "dq": to_base64url_uint(numbers.dmq1).decode(),
                    "qi": to_base64url_uint(numbers.iqmp).decode(),
                }
            elif hasattr(key_obj, "verify"):
                numbers = key_obj.public_numbers()
                obj = {
                    "kty": "RSA",
                    "key_ops": ["verify"],
                    "n": to_base64url_uint(numbers.n).decode(),
                    "e": to_base64url_uint(numbers.e).decode(),
                }
            else:
                raise InvalidKeyError("Not a public or private key")

            return obj if as_dict else json.dumps(obj)

        # -- from_jwk helpers -----------------------------------------------

        @staticmethod
        def _parse_jwk_obj(jwk: str | JWKDict) -> JWKDict:
            """Parse and type-check the raw JWK input."""
            try:
                if isinstance(jwk, str):
                    return json.loads(jwk)
                if isinstance(jwk, dict):
                    return jwk
                raise ValueError
            except ValueError:
                raise InvalidKeyError("Key is not valid JSON") from None

        @staticmethod
        def _validate_rsa_key_params(obj: JWKDict) -> None:
            """Validate top-level RSA constraints."""
            if obj.get("kty") != "RSA":
                raise InvalidKeyError("Not an RSA key")
            if "oth" in obj:
                raise InvalidKeyError(
                    "Unsupported RSA private key: > 2 primes not supported"
                )

        @staticmethod
        def _build_rsa_public_numbers(obj: JWKDict) -> RSAPublicNumbers:
            """Construct RSAPublicNumbers from JWK parameters."""
            return RSAPublicNumbers(
                from_base64url_uint(obj["e"]),
                from_base64url_uint(obj["n"]),
            )

        @staticmethod
        def _build_rsa_private_numbers(
            obj: JWKDict, public_numbers: RSAPublicNumbers
        ) -> RSAPrivateNumbers:
            """
            Construct RSAPrivateNumbers, handling both CRT and minimal-key paths.
            """
            other_props = ["p", "q", "dp", "dq", "qi"]
            props_found = [prop in obj for prop in other_props]
            any_props_found = any(props_found)

            if any_props_found and not all(props_found):
                raise InvalidKeyError(
                    "RSA key must include all parameters if any are present besides d"
                )

            d = from_base64url_uint(obj["d"])

            if any_props_found:
                return RSAPrivateNumbers(
                    d=d,
                    p=from_base64url_uint(obj["p"]),
                    q=from_base64url_uint(obj["q"]),
                    dmp1=from_base64url_uint(obj["dp"]),
                    dmq1=from_base64url_uint(obj["dq"]),
                    iqmp=from_base64url_uint(obj["qi"]),
                    public_numbers=public_numbers,
                )

            p, q = rsa_recover_prime_factors(public_numbers.n, d, public_numbers.e)
            return RSAPrivateNumbers(
                d=d, p=p, q=q,
                dmp1=rsa_crt_dmp1(d, p),
                dmq1=rsa_crt_dmq1(d, q),
                iqmp=rsa_crt_iqmp(p, q),
                public_numbers=public_numbers,
            )

        @staticmethod
        def from_jwk(jwk: str | JWKDict) -> AllowedRSAKeys:
            """Deserialise an RSA key from a JWK string or dict."""
            obj = RSAAlgorithm._parse_jwk_obj(jwk)
            RSAAlgorithm._validate_rsa_key_params(obj)

            if "d" in obj and "e" in obj and "n" in obj:
                pub = RSAAlgorithm._build_rsa_public_numbers(obj)
                priv = RSAAlgorithm._build_rsa_private_numbers(obj, pub)
                return priv.private_key()

            if "n" in obj and "e" in obj:
                return RSAAlgorithm._build_rsa_public_numbers(obj).public_key()

            raise InvalidKeyError("Not a public or private key")

        def sign(self, msg: bytes, key: RSAPrivateKey) -> bytes:
            return key.sign(msg, padding.PKCS1v15(), self.hash_alg())

        def verify(self, msg: bytes, key: RSAPublicKey, sig: bytes) -> bool:
            try:
                key.verify(sig, msg, padding.PKCS1v15(), self.hash_alg())
                return True
            except InvalidSignature:
                return False

    # -----------------------------------------------------------------------
    # ECAlgorithm — inherits Algorithm + JWKSerializable
    # -----------------------------------------------------------------------

    class ECAlgorithm(Algorithm, JWKSerializable):
        """
        Signs and verifies using ECDSA and the specified hash function.
        """

        SHA256: ClassVar[type[hashes.HashAlgorithm]] = hashes.SHA256
        SHA384: ClassVar[type[hashes.HashAlgorithm]] = hashes.SHA384
        SHA512: ClassVar[type[hashes.HashAlgorithm]] = hashes.SHA512

        _crypto_key_types = cast(
            tuple[type[AllowedKeys], ...],
            get_args(Union[EllipticCurvePrivateKey, EllipticCurvePublicKey]),
        )

        # OCP: adding a curve = one dict entry, no method edits required.
        _CURVE_MAP: ClassVar[dict[str, tuple[type[EllipticCurve], int]]] = {
            "P-256":     (SECP256R1, 32),
            "P-384":     (SECP384R1, 48),
            "P-521":     (SECP521R1, 66),
            "secp256k1": (SECP256K1, 32),
        }

        def __init__(
            self,
            hash_alg: type[hashes.HashAlgorithm],
            expected_curve: type[EllipticCurve] | None = None,
        ) -> None:
            self.hash_alg = hash_alg
            self.expected_curve = expected_curve

        def _validate_curve(self, key: AllowedECKeys) -> None:
            """Raise if the key's curve does not match the expected curve."""
            if self.expected_curve is None:
                return
            if not isinstance(key.curve, self.expected_curve):
                raise InvalidKeyError(
                    f"The key's curve '{key.curve.name}' does not match the "
                    f"expected curve '{self.expected_curve.name}' for this algorithm"
                )

        def prepare_key(self, key: AllowedECKeys | str | bytes) -> AllowedECKeys:
            if isinstance(key, self._crypto_key_types):
                ec_key = cast(AllowedECKeys, key)
                self._validate_curve(ec_key)
                return ec_key

            if not isinstance(key, (bytes, str)):
                raise TypeError("Expecting a PEM-formatted key.")

            key_bytes = force_bytes(key)
            try:
                if key_bytes.startswith(b"ecdsa-sha2-"):
                    public_key: PublicKeyTypes = load_ssh_public_key(key_bytes)
                else:
                    public_key = load_pem_public_key(key_bytes)
                self.check_crypto_key_type(public_key)
                ec_public_key = cast(EllipticCurvePublicKey, public_key)
                self._validate_curve(ec_public_key)
                return ec_public_key
            except ValueError:
                private_key = load_pem_private_key(key_bytes, password=None)
                self.check_crypto_key_type(private_key)
                ec_private_key = cast(EllipticCurvePrivateKey, private_key)
                self._validate_curve(ec_private_key)
                return ec_private_key

        def sign(self, msg: bytes, key: EllipticCurvePrivateKey) -> bytes:
            return der_to_raw_signature(
                key.sign(msg, ECDSA(self.hash_alg())), key.curve
            )

        def verify(self, msg: bytes, key: AllowedECKeys, sig: bytes) -> bool:
            try:
                der_sig = raw_to_der_signature(sig, key.curve)
            except ValueError:
                return False
            try:
                public_key = (
                    key.public_key()
                    if isinstance(key, EllipticCurvePrivateKey)
                    else key
                )
                public_key.verify(der_sig, msg, ECDSA(self.hash_alg()))
                return True
            except InvalidSignature:
                return False

        @overload
        @staticmethod
        def to_jwk(key_obj: AllowedECKeys, as_dict: Literal[True]) -> JWKDict: ...

        @overload
        @staticmethod
        def to_jwk(
            key_obj: AllowedECKeys, as_dict: Literal[False] = False
        ) -> str: ...

        @staticmethod
        def to_jwk(key_obj: AllowedECKeys, as_dict: bool = False) -> JWKDict | str:
            if isinstance(key_obj, EllipticCurvePrivateKey):
                public_numbers = key_obj.public_key().public_numbers()
            elif isinstance(key_obj, EllipticCurvePublicKey):
                public_numbers = key_obj.public_numbers()
            else:
                raise InvalidKeyError("Not a public or private key")

            # Reverse-lookup curve name from _CURVE_MAP
            crv = next(
                (
                    name
                    for name, (cls, _) in ECAlgorithm._CURVE_MAP.items()
                    if isinstance(key_obj.curve, cls)
                ),
                None,
            )
            if crv is None:
                raise InvalidKeyError(f"Invalid curve: {key_obj.curve}")

            obj: dict[str, Any] = {
                "kty": "EC",
                "crv": crv,
                "x": to_base64url_uint(
                    public_numbers.x, bit_length=key_obj.curve.key_size
                ).decode(),
                "y": to_base64url_uint(
                    public_numbers.y, bit_length=key_obj.curve.key_size
                ).decode(),
            }

            if isinstance(key_obj, EllipticCurvePrivateKey):
                obj["d"] = to_base64url_uint(
                    key_obj.private_numbers().private_value,
                    bit_length=key_obj.curve.key_size,
                ).decode()

            return obj if as_dict else json.dumps(obj)

        # -- from_jwk helpers -----------------------------------------------

        @staticmethod
        def _parse_ec_jwk_obj(jwk: str | JWKDict) -> JWKDict:
            """Parse and type-check the raw JWK input."""
            try:
                if isinstance(jwk, str):
                    return json.loads(jwk)
                if isinstance(jwk, dict):
                    return jwk
                raise ValueError
            except ValueError:
                raise InvalidKeyError("Key is not valid JSON") from None

        @staticmethod
        def _resolve_ec_curve(
            curve_name: str | None, x: bytes, y: bytes
        ) -> EllipticCurve:
            """Resolve curve name → instance, validating coordinate lengths."""
            if curve_name not in ECAlgorithm._CURVE_MAP:
                raise InvalidKeyError(f"Invalid curve: {curve_name}")
            curve_cls, expected_len = ECAlgorithm._CURVE_MAP[curve_name]
            if len(x) != expected_len or len(y) != expected_len:
                raise InvalidKeyError(
                    f"Coords should be {expected_len} bytes for curve {curve_name}"
                )
            return curve_cls()

        @staticmethod
        def _build_ec_public_numbers(
            x: bytes, y: bytes, curve: EllipticCurve
        ) -> EllipticCurvePublicNumbers:
            """Construct EllipticCurvePublicNumbers from raw coordinate bytes."""
            return EllipticCurvePublicNumbers(
                x=int.from_bytes(x, byteorder="big"),
                y=int.from_bytes(y, byteorder="big"),
                curve=curve,
            )

        @staticmethod
        def _build_ec_private_key(
            obj: JWKDict,
            public_numbers: EllipticCurvePublicNumbers,
            coord_len: int,
            curve_name: str,
        ) -> EllipticCurvePrivateKey:
            """Construct a private key, validating the scalar d length."""
            d = base64url_decode(obj.get("d"))
            if len(d) != coord_len:
                raise InvalidKeyError(
                    f"D should be {coord_len} bytes for curve {curve_name}"
                )
            return EllipticCurvePrivateNumbers(
                int.from_bytes(d, byteorder="big"), public_numbers
            ).private_key()

        @staticmethod
        def from_jwk(jwk: str | JWKDict) -> AllowedECKeys:
            """Deserialise an EC key from a JWK string or dict."""
            obj = ECAlgorithm._parse_ec_jwk_obj(jwk)

            if obj.get("kty") != "EC":
                raise InvalidKeyError("Not an Elliptic curve key")
            if "x" not in obj or "y" not in obj:
                raise InvalidKeyError("Not an Elliptic curve key")

            x = base64url_decode(obj.get("x"))
            y = base64url_decode(obj.get("y"))
            curve_name = obj.get("crv")

            curve = ECAlgorithm._resolve_ec_curve(curve_name, x, y)
            public_numbers = ECAlgorithm._build_ec_public_numbers(x, y, curve)

            if "d" not in obj:
                return public_numbers.public_key()

            _, expected_len = ECAlgorithm._CURVE_MAP[curve_name]
            return ECAlgorithm._build_ec_private_key(
                obj, public_numbers, expected_len, curve_name
            )

    # -----------------------------------------------------------------------
    # RSAPSSAlgorithm — inherits RSAAlgorithm (which already has JWKSerializable)
    # -----------------------------------------------------------------------

    class RSAPSSAlgorithm(RSAAlgorithm):
        """Signs and verifies using RSASSA-PSS with MGF1."""

        def sign(self, msg: bytes, key: RSAPrivateKey) -> bytes:
            return key.sign(
                msg,
                padding.PSS(
                    mgf=padding.MGF1(self.hash_alg()),
                    salt_length=self.hash_alg().digest_size,
                ),
                self.hash_alg(),
            )

        def verify(self, msg: bytes, key: RSAPublicKey, sig: bytes) -> bool:
            try:
                key.verify(
                    sig, msg,
                    padding.PSS(
                        mgf=padding.MGF1(self.hash_alg()),
                        salt_length=self.hash_alg().digest_size,
                    ),
                    self.hash_alg(),
                )
                return True
            except InvalidSignature:
                return False

    # -----------------------------------------------------------------------
    # OKPAlgorithm — inherits Algorithm + JWKSerializable
    # OCP: _CURVE_MAP replaces repeated if/elif curve checks
    # -----------------------------------------------------------------------

    class OKPAlgorithm(Algorithm, JWKSerializable):
        """
        Signs and verifies using EdDSA (Ed25519 / Ed448).

        Requires ``cryptography >= 2.6``.
        """

        _crypto_key_types = cast(
            tuple[type[AllowedKeys], ...],
            get_args(
                Union[
                    Ed25519PrivateKey, Ed25519PublicKey,
                    Ed448PrivateKey,   Ed448PublicKey,
                ]
            ),
        )

        # OCP: maps curve name → (public-key class, private-key class)
        _CURVE_MAP: ClassVar[dict[str, tuple[type, type]]] = {
            "Ed25519": (Ed25519PublicKey, Ed25519PrivateKey),
            "Ed448":   (Ed448PublicKey,   Ed448PrivateKey),
        }

        def __init__(self, **kwargs: Any) -> None:
            pass

        def prepare_key(self, key: AllowedOKPKeys | str | bytes) -> AllowedOKPKeys:
            if not isinstance(key, (str, bytes)):
                self.check_crypto_key_type(key)
                return key

            key_str = key.decode("utf-8") if isinstance(key, bytes) else key
            key_bytes = key.encode("utf-8") if isinstance(key, str) else key

            loaded_key: PublicKeyTypes | PrivateKeyTypes
            if "-----BEGIN PUBLIC" in key_str:
                loaded_key = load_pem_public_key(key_bytes)
            elif "-----BEGIN PRIVATE" in key_str:
                loaded_key = load_pem_private_key(key_bytes, password=None)
            elif key_str[:4] == "ssh-":
                loaded_key = load_ssh_public_key(key_bytes)
            else:
                raise InvalidKeyError("Not a public or private key")

            self.check_crypto_key_type(loaded_key)
            return cast("AllowedOKPKeys", loaded_key)

        def sign(
            self, msg: str | bytes, key: Ed25519PrivateKey | Ed448PrivateKey
        ) -> bytes:
            """Sign *msg* using the EdDSA private *key*."""
            msg_bytes = msg.encode("utf-8") if isinstance(msg, str) else msg
            return key.sign(msg_bytes)

        def verify(
            self, msg: str | bytes, key: AllowedOKPKeys, sig: str | bytes
        ) -> bool:
            """Verify *sig* against *msg* using the EdDSA *key*."""
            try:
                msg_bytes = msg.encode("utf-8") if isinstance(msg, str) else msg
                sig_bytes = sig.encode("utf-8") if isinstance(sig, str) else sig
                public_key = (
                    key.public_key()
                    if isinstance(key, (Ed25519PrivateKey, Ed448PrivateKey))
                    else key
                )
                public_key.verify(sig_bytes, msg_bytes)
                return True
            except InvalidSignature:
                return False

        @overload
        @staticmethod
        def to_jwk(key: AllowedOKPKeys, as_dict: Literal[True]) -> JWKDict: ...

        @overload
        @staticmethod
        def to_jwk(
            key: AllowedOKPKeys, as_dict: Literal[False] = False
        ) -> str: ...

        @staticmethod
        def to_jwk(key: AllowedOKPKeys, as_dict: bool = False) -> JWKDict | str:
            if isinstance(key, (Ed25519PublicKey, Ed448PublicKey)):
                x = key.public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw)
                crv = "Ed25519" if isinstance(key, Ed25519PublicKey) else "Ed448"
                obj = {
                    "x": base64url_encode(force_bytes(x)).decode(),
                    "kty": "OKP",
                    "crv": crv,
                }
                return obj if as_dict else json.dumps(obj)

            if isinstance(key, (Ed25519PrivateKey, Ed448PrivateKey)):
                d = key.private_bytes(
                    encoding=Encoding.Raw,
                    format=PrivateFormat.Raw,
                    encryption_algorithm=NoEncryption(),
                )
                x = key.public_key().public_bytes(
                    encoding=Encoding.Raw, format=PublicFormat.Raw
                )
                crv = "Ed25519" if isinstance(key, Ed25519PrivateKey) else "Ed448"
                obj = {
                    "x": base64url_encode(force_bytes(x)).decode(),
                    "d": base64url_encode(force_bytes(d)).decode(),
                    "kty": "OKP",
                    "crv": crv,
                }
                return obj if as_dict else json.dumps(obj)

            raise InvalidKeyError("Not a public or private key")

        @staticmethod
        def from_jwk(jwk: str | JWKDict) -> AllowedOKPKeys:
            """Deserialise an OKP key from a JWK string or dict."""
            try:
                obj = json.loads(jwk) if isinstance(jwk, str) else jwk
                if not isinstance(obj, dict):
                    raise ValueError
            except ValueError:
                raise InvalidKeyError("Key is not valid JSON") from None

            if obj.get("kty") != "OKP":
                raise InvalidKeyError("Not an Octet Key Pair")

            curve = obj.get("crv")
            if curve not in OKPAlgorithm._CURVE_MAP:
                raise InvalidKeyError(f"Invalid curve: {curve}")

            if "x" not in obj:
                raise InvalidKeyError('OKP should have "x" parameter')

            x = base64url_decode(obj.get("x"))
            pub_cls, priv_cls = OKPAlgorithm._CURVE_MAP[curve]

            try:
                if "d" not in obj:
                    return pub_cls.from_public_bytes(x)
                d = base64url_decode(obj.get("d"))
                return priv_cls.from_private_bytes(d)
            except ValueError as err:
                raise InvalidKeyError("Invalid key parameter") from err
