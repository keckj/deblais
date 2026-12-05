#!/bin/bash
# Build the external solvers for the node that runs this script (-march=native).
# Run from the campaign directory; sources are checked out in src/ at the pinned revisions.
set -euo pipefail
mkdir -p bin
E=tools/eigen-3.4.0
CXX="g++ -march=native -DNDEBUG"
$CXX -std=c++17 -O3 -DGRIDOT -Isrc/GridOT -Itools/lemon/include cpu/wrapper.cpp -o bin/gridot \
    -Ltools/lemon/lib -lemon
# Flags of the upstream network_simplex Makefile.
$CXX -std=c++11 -Ofast -fno-signed-zeros -fno-trapping-math -fopenmp -frename-registers \
    -funroll-loops -DBONNEEL -Isrc/network_simplex cpu/wrapper.cpp -o bin/network_simplex
$CXX -std=c++20 -O3 -fopenmp -I$E -Isrc/BSP-OT cpu/wrapper.cpp -o bin/bspot
# MatryoshkaIIO: upstream Makefile, plus the sparse plan export of iio_export.py.
python3 cpu/iio_export.py src/MatryoshkaIIO
make -s -C src/MatryoshkaIIO
# Its README prescribes MYEPS = 1e-12 for the 512 x 512 instances: a second build for that side.
rm -rf scratch/iio512 && mkdir -p scratch && cp -r src/MatryoshkaIIO scratch/iio512
sed -i 's/^#define MYEPS .*/#define MYEPS           1.0e-12/' scratch/iio512/src/util.h
grep -q '^#define MYEPS *1.0e-12$' scratch/iio512/src/util.h
make -s -C scratch/iio512 clean && make -s -C scratch/iio512
cp scratch/iio512/bin/iio bin/iio512
for s in BSP-OT GridOT MatryoshkaIIO network_simplex; do
    echo "$s $(git -C src/$s rev-parse HEAD)"
done > bin/revisions.txt
echo "LEMON hg a278d16bd2d0 (GridOT dependency)" >> bin/revisions.txt
echo "MatryoshkaIIO-512 build with MYEPS 1.0e-12 for side 512" >> bin/revisions.txt
g++ --version | head -1 >> bin/revisions.txt
