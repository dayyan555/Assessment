"""Compatibility wrapper for Section 1 evaluation."""

from section1.eval import *  # noqa: F401,F403
from section1 import eval as _impl

# Re-export private helpers used by existing tests.
_tokenize = _impl._tokenize
_token_overlap = _impl._token_overlap


if __name__ == "__main__":
    raise SystemExit(_impl.main())
