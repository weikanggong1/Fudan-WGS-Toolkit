"""Multi-phenotype STAAR-compatible association tests."""


def __getattr__(name):
    if name in ("run_fast_wgs", "main"):
        from . import workflow
        return getattr(workflow, name)
    raise AttributeError(name)
