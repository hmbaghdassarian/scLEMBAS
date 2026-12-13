"""Explicit helpers; importing this module does not change CPA's model code."""
import os
from contextlib import contextmanager

from pytorch_lightning.callbacks import Callback, EarlyStopping
from scvi.train._callbacks import SaveBestState


class DisableValidationCallbacks(Callback):
    """Keep final weights when CPA trains without validation."""

    def on_fit_start(self, trainer, pl_module):
        trainer.callbacks = [
            callback for callback in trainer.callbacks
            if not isinstance(callback, (EarlyStopping, SaveBestState))
        ]


def enable_null_reader():
    """Teach this older AnnData reader to reconstruct serialized None values."""
    import h5py
    from anndata._io.specs.registry import IOSpec, _REGISTRY

    @_REGISTRY.register_read(h5py.Dataset, IOSpec("null", "0.1.0"))
    def read_null(elem, *, _reader):
        return None


def read_tf_activity(filename):
    """Read the H5AD, including null metadata, without loading model pickles."""
    import anndata
    enable_null_reader()
    return anndata.read_h5ad(filename)


@contextmanager
def _trusted_checkpoint_loading():
    # Old scvi does not pass weights_only to torch.load. Limit the override
    # to this explicit call rather than weakening every checkpoint load.
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def load_trusted_cpa(dir_path, *, adata=None, use_gpu=True):
    """Load your own trusted CPA checkpoint using legacy scvi serialization.

    This enables pickle-based loading for this call. Do not use it with an
    untrusted checkpoint. The temporary environment setting is process-wide;
    avoid concurrent unrelated checkpoint loads during this call.
    """
    import cpa
    with _trusted_checkpoint_loading():
        return cpa.CPA.load(dir_path, adata=adata, use_gpu=use_gpu)
