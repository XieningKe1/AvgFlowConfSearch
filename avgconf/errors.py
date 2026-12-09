"""Typed errors with stable machine-readable codes.

The workflow keeps a small, fixed vocabulary so a batch report can classify a
failure without parsing prose.  Exit codes 10-14 are the AvgFlow launcher
contract inherited from the original RPH implementation:

===== ==============================
code  meaning
===== ==============================
10    no CUDA GPU backend
11    OOM / launcher hard failure
12    atom limit / element / stereo definition
13    checkpoint or generation-config problem
14    low stereo yield (accepted < target)
===== ==============================
"""

from __future__ import annotations

from typing import Any, Mapping

EXIT_NO_GPU = 10
EXIT_OOM = 11
EXIT_ATOM_LIMIT = 12
EXIT_CHECKPOINT = 13
EXIT_LOW_YIELD = 14


class ConfSearchError(RuntimeError):
    """Base class for every workflow error."""

    code: str = "confsearch_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        if code is not None:
            self.code = str(code)
        self.message = str(message)
        self.extra: dict[str, Any] = dict(extra or {})
        super().__init__(f"{self.code}: {message}")


class PreflightError(ConfSearchError):
    """A molecule/config cannot enter the GPU generation stage."""

    code = "preflight_failed"


class GenerationError(ConfSearchError):
    """The GPU generation job did not produce a usable seed bank."""

    code = "generation_failed"

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = EXIT_OOM,
        reason: str = "generation_failed",
        failure_type: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        self.exit_code = int(exit_code)
        self.reason = str(reason)
        self.failure_type = str(failure_type or reason)
        super().__init__(
            message,
            code=f"avgflow_{self.exit_code}:{self.reason}",
            extra=extra,
        )


class SearchError(ConfSearchError):
    """The CPU refinement stage failed."""

    code = "search_failed"


__all__ = [
    "ConfSearchError",
    "PreflightError",
    "GenerationError",
    "SearchError",
    "EXIT_NO_GPU",
    "EXIT_OOM",
    "EXIT_ATOM_LIMIT",
    "EXIT_CHECKPOINT",
    "EXIT_LOW_YIELD",
]
