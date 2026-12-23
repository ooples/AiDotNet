"""Runs ICU's transliterators and number formats through ctypes, for the scripts that prepare data and references.

Set ICU_BIN to the directory with ICU 79's Windows binaries (github.com/unicode-org/icu, licence Unicode-3.0).
"""
import ctypes
import os

VERSION = "79"
_bin = os.environ["ICU_BIN"]
os.add_dll_directory(_bin)
_uc = ctypes.CDLL(os.path.join(_bin, f"icuuc{VERSION}.dll"))
_i18n = ctypes.CDLL(os.path.join(_bin, f"icuin{VERSION}.dll"))


def _utf16(text):
    data = text.encode("utf-16-le", "surrogatepass")
    buffer = (ctypes.c_uint16 * (len(data) // 2 + 1))()
    ctypes.memmove(buffer, data, len(data))
    return buffer, len(data) // 2


def _text(buffer, length):
    return bytes(buffer)[:2 * length].decode("utf-16-le", "replace")


class Transliterator:
    """An ICU transliterator by identifier, or compiled from rules."""

    def __init__(self, identifier, rules=None):
        error = ctypes.c_int(0)
        name, length = _utf16(identifier)
        source, source_length = _utf16(rules) if rules else (None, 0)
        create = getattr(_i18n, f"utrans_openU_{VERSION}")
        create.restype = ctypes.c_void_p
        self._handle = create(name, length, 0, source, source_length, None, ctypes.byref(error))
        if error.value > 0 or not self._handle:
            raise ValueError(f"{identifier}: ICU error {error.value}")

    def __call__(self, text):
        source, length = _utf16(text)
        capacity = length * 20 + 200
        buffer = (ctypes.c_uint16 * capacity)()
        ctypes.memmove(buffer, source, 2 * length)
        size, limit, error = ctypes.c_int(length), ctypes.c_int(length), ctypes.c_int(0)
        getattr(_i18n, f"utrans_transUChars_{VERSION}")(
            ctypes.c_void_p(self._handle), buffer, ctypes.byref(size), capacity, 0, ctypes.byref(limit), ctypes.byref(error))
        if error.value > 0:
            raise ValueError(f"ICU error {error.value}")
        return _text(buffer, size.value)
