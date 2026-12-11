#!/bin/sh
# Formats the C++ and Python sources of the library, its tests and its examples.
#
#   tools/format.sh           rewrites the files that are not formatted
#   tools/format.sh --check   lists them and fails if there is one
#
# The CI runs the check with clang-format 14.0.6 and black 25.1.0:
#
#   pip install clang-format==14.0.6 black==25.1.0
#
# CLANG_FORMAT and BLACK name other binaries.
set -eu
cd "$(dirname "$0")/.."
check=false
[ "${1:-}" = "--check" ] && check=true
clang_format="${CLANG_FORMAT:-clang-format}"
black="${BLACK:-black}"
cpp=$(find include tests/cpp examples python \( -name '*.hpp' -o -name '*.cpp' \) | sort)
python="python tests/python examples tools"

# clang-format leaves the indentation of a line DEBLAIS_OMP(... for ...) as it
# finds it, wrong or right: the keyword is hidden from it while it runs. The
# work is done on a copy, so that a file already formatted keeps its date.
copy=$(mktemp -d)
trap 'rm -rf "$copy"' EXIT
cp .clang-format "$copy"
tar -cf - $cpp | tar -xf - -C "$copy"
(
  cd "$copy"
  sed -i -E '/^\s*DEBLAIS_OMP\(/ s/\bfor\b/f0r/g' $cpp
  "$clang_format" -i $cpp
  sed -i -E '/^\s*DEBLAIS_OMP\(/ s/\bf0r\b/for/g' $cpp
)
status=0
for file in $cpp; do
  cmp -s "$file" "$copy/$file" && continue
  if $check; then
    echo "not formatted: $file"
    status=1
  else
    cp "$copy/$file" "$file"
    echo "formatted: $file"
  fi
done
if $check; then
  "$black" --quiet --check $python || status=1
else
  "$black" --quiet $python
fi
exit $status
