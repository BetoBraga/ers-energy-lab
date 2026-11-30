"""Rebuild data/nasa_rw/ from the original NASA archive (about 1 GB download).

    python scripts/extract_nasa_subset.py /path/to/<unzipped room-temperature random-walk folder>

The archive is "11. Randomized Battery Usage Data Set" from the NASA Ames Prognostics Data
Repository (see erslab.nasa.RAW_URL); inside it, unzip
"2. Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post.zip".
"""

import sys
from pathlib import Path

from erslab import nasa

root = Path(sys.argv[1]) / "data" / "Matlab"
nasa.extract_subset(root / "RW4.mat", nasa.DATA_DIR, cycles=(1, 2, 3, 400))
nasa.extract_subset(root / "RW3.mat", nasa.DATA_DIR, cycles=(1, 2))
print(f"wrote {nasa.DATA_DIR}")
