"""PathWise: pathology image vector database and retrieval-augmented generation."""

import os

# On macOS, PyTorch and faiss-cpu each ship their own OpenMP runtime. With more
# than one OpenMP thread, a FAISS search after PLIP has run segfaults the process.
# These must be set before torch or faiss is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.1.0"
