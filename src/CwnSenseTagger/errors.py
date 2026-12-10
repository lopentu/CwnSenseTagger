__all__ = ["NoCandidatesError"]


class NoCandidatesError(ValueError):
    """Raised when a target word has no candidate CWN senses or dot types."""
