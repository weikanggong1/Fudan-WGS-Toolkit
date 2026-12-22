"""Single-sample preprocessing, PLINK preparation and multi-phenotype analysis."""

__version__ = "0.17.0.dev12"
__all__ = ["single_subj_preprocessing", "prepare_WGS_data", "run_fast_wgs"]


def __getattr__(name):
    if name == "single_subj_preprocessing":
        from .single_preprocessing import single_subj_preprocessing

        return single_subj_preprocessing
    if name == "prepare_WGS_data":
        from .prepare import prepare_WGS_data

        return prepare_WGS_data
    if name == "run_fast_wgs":
        from .fast_glm import run_fast_wgs

        return run_fast_wgs
    raise AttributeError(name)
