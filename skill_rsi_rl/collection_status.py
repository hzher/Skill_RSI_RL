"""Separate valid but uninformative samples from failed or invalid execution."""


class NoPreferenceSignal(ValueError):
    def __init__(self, reason, *, code, scores=None):
        super().__init__(reason)
        self.code = code
        self.scores = scores


class CollectionExhausted(RuntimeError):
    def __init__(self, path, *, valid_groups, failed_groups, required_groups):
        self.valid_groups = valid_groups
        self.failed_groups = failed_groups
        self.required_groups = required_groups
        super().__init__(
            f"collection incomplete: {valid_groups} valid groups, {failed_groups} failed groups, "
            f"{required_groups} preference groups required; inspect {path / 'no-update.json'}")
