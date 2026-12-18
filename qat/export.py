"""Copy the base GGUF and replace trained Q4_K tensors in place: same types, same size."""
from pathlib import Path
import shutil
import sys

import gguf
import numpy as np


def main(base, out, arrays):
    tensors = {t.name: t for t in gguf.GGUFReader(base).tensors}
    if out.exists():
        raise FileExistsError(out)
    shutil.copyfile(base, out)
    with out.open("r+b") as f:
        for path in arrays:
            t = tensors[path.name.removesuffix(".npy")]
            data = np.load(path)
            if t.tensor_type.name != "Q4_K" or data.nbytes != t.n_bytes:
                raise ValueError(f"{path} does not fit {t.name}")
            f.seek(int(t.data_offset))
            f.write(data.tobytes())
    print(f"Replaced {len(arrays)} tensors in {out}, {out.stat().st_size} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
