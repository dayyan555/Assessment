"""Compatibility wrapper for Section 4 bonus metric."""

from section4.bonus import *  # noqa: F401,F403
from section4 import bonus as _impl


if __name__ == "__main__":
    _impl.example_sfs_cer_divergence()
