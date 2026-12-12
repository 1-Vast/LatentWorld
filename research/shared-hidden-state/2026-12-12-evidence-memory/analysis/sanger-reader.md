# Streaming the Sanger RNA counts

Use the [intake manifest](../evidence/sanger-intake.md) and [reader](../sanger_reader.cpp) from the EM12 directory on a little-endian, 64-bit Linux host. Build with a current C++17 compiler. The production reader expects a Matrix Market coordinate real general file with 713,403 cell rows, 23,537 gene columns and 1,466,970,838 entries. The feature file supplies 64 or 2,048 distinct one-based column IDs in the intended output order, one integer per line. Supply one expected library size per cell in matrix order. A file containing only `-1` disables that comparison and requires a separate audit.

```bash
set -euo pipefail
g++ -O3 -std=c++17 -Wall -Wextra sanger_reader.cpp -o sanger_reader
python -B sanger_recover.py stream | gzip -dc | ./sanger_reader gene_indices.txt libraries.txt output.u32
```

Use a fresh destination. Accept all three files together only after the **whole pipeline** exits successfully. The upstream stages check chunk identity and gzip integrity. A reader of decoded stdin alone cannot verify those checks. Failed pipelines can leave files on disk.

| Headerless file | NumPy dtype and C-order shape | Contents |
|---|---|---|
| `output.u32` | `<u4 (713403, width)` | Unnormalized requested counts. Unlisted coordinates are zero. |
| `output.u32.libs` | `<u8 (713403,)` | Row totals across all deposited genes. |
| `output.u32.cols` | `<u8 (23537, 2)` | Total counts and number of strictly positive records per original gene. |

Input order is unrestricted. A bitmap catches duplicate coordinates on the requested panel, including explicit zeros. Outside that panel repeated coordinates contribute separately, so compare the second summary column to the published detection counts. Check both marginal totals and report row discrepancies against both metadata fields. A filtered matrix may have smaller library sums than the preprocessing metadata. Keep those discrepancies visible. The wide output and bitmap require about 6.1 GB of RAM.

## Independent small test

This flag has fixed dimensions, panel order (5, 2) and expected row, column and panel results. It writes no files. Run the following in the directory containing the executable. The final valid record deliberately lacks a newline.

```python
import subprocess

sample = b"""%%MatrixMarket matrix coordinate real general
% unsorted fixture
3 5 7
3 2 9e0
1 5 3.000
2 1 4294967296
1 1 .4E1
2 2 0
1 2 1200e-2
3 4 1"""

def read(blob):
    return subprocess.run(["./sanger_reader", "--fixture"], input=blob, capture_output=True)

assert read(sample).returncode == 0
assert read(sample.replace(b"\n", b"\r\n") + b"\r\n").returncode == 0
for old, new, cause in [
    (b"real", b"integer", b"banner"),
    (b"3 5 7", b"5 3 7", b"dimensions"),
    (b"3 4 1", b"2 2 1", b"duplicate"),
    (b"3 4 1", b"0 4 1", b"coordinate"),
    (b"3 4 1", b"3 4 2", b"library mismatch"),
    (b"3 4 1", b"3 4 1.00000000000000001", b"fractional"),
    (b"3 4 1", b"3 4 -1", b"invalid count"),
    (b"3 4 1", b"3 4 1 x", b"invalid count"),
    (b"1 5 3.000", b"1 5 4294967296", b"panel count"),
    (b"3 4 1", b"3 4 18446744073709551615", b"total overflow"),
    (b"\n3 4 1", b"", b"truncated"),
    (b"3 4 1", b"3 4 1\n3 1 1", b"extra"),
]:
    result = read(sample.replace(old, new))
    assert result.returncode and cause in result.stderr, (old, new, result.stderr)
```
