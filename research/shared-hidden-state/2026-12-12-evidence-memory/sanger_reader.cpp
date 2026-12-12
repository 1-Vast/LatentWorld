// Stream the author's cell-by-gene Matrix Market file, retaining the requested axis.
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using U32 = std::uint32_t;
using U64 = std::uint64_t;
using View = std::string_view;
using Error = std::runtime_error;
static_assert(sizeof(std::size_t) >= 8, "A 64-bit build is required");

// Preserve record boundaries without allocating a string per coordinate.
class Lines {
    std::vector<char> bytes = std::vector<char>(4 << 20);
    std::size_t pos = 0, end = 0;
public:
    U64 number = 0;
    bool next(View& s) {
        for (;;) {
            const char* start = bytes.data() + pos;
            const char* nl = static_cast<const char*>(std::memchr(start, '\n', end - pos));
            if (nl || std::feof(stdin)) {
                if (pos == end) return false;
                s = View(start, nl ? std::size_t(nl - start) : end - pos);
                pos += s.size() + (nl != nullptr);
                if (!s.empty() && s.back() == '\r') s.remove_suffix(1);
                ++number;
                return true;
            }
            if (end - pos == bytes.size()) throw Error("oversized record");
            if (pos != end) std::memmove(bytes.data(), start, end - pos);
            end -= pos;
            pos = 0;
            end += std::fread(bytes.data() + end, 1, bytes.size() - end, stdin);
            if (std::ferror(stdin)) throw Error("stdin read failed");
        }
    }
};

inline bool space(char c) { return c == ' ' || c == '\t'; }

inline View trim(View s) {
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
}

inline U32 index_field(const char*& p, const char* end) {
    U32 v;
    auto r = std::from_chars(p, end, v);
    if (r.ec != std::errc{} || r.ptr == end || !space(*r.ptr)) throw Error("bad index or separator");
    p = r.ptr + 1;
    while (p != end && space(*p)) ++p;
    return v;
}

// Parse base-ten reals exactly. A rounded double could hide a fractional count.
U64 exact_real(const char* p, const char* end) {
    const char* first = p;
    const char* dot = nullptr;
    while (p != end && *p != 'e' && *p != 'E') {
        if (*p == '.' && !dot) dot = p;
        else if (*p < '0' || *p > '9') throw Error("invalid count");
        ++p;
    }
    if (p - first <= int(dot != nullptr)) throw Error("missing count digits");
    const char* last = p;
    std::int64_t shift = dot ? dot + 1 - last : 0;
    if (p != end) {
        ++p;
        bool neg = p != end && *p == '-';
        if (p != end && (*p == '+' || neg)) ++p;
        U32 exponent;
        auto r = std::from_chars(p, end, exponent);
        if (r.ec != std::errc{} || r.ptr != end) throw Error("invalid exponent");
        shift += neg ? -std::int64_t(exponent) : std::int64_t(exponent);
    }
    while (last != first && (last[-1] == '0' || last[-1] == '.')) {
        if (*--last == '0') ++shift;
    }
    if (last == first) return 0;
    if (shift < 0) throw Error("fractional count");
    U64 value = 0;
    auto append = [&](U64 d) {
        if (value > (UINT64_MAX - d) / 10) throw Error("count overflow");
        value = value * 10 + d;
    };
    for (p = first; p != last; ++p)
        if (*p != '.') append(U64(*p - '0'));
    while (shift-- > 0) append(0);
    return value;
}

inline U64 count_field(const char* p, const char* end) {
    if (p != end && *p == '+') ++p;
    U64 v;
    auto r = std::from_chars(p, end, v);
    return r.ptr == end && r.ec == std::errc{} ? v : exact_real(p, end);
}

std::vector<U64> table(const char* path, bool library, U32 limit) {
    std::ifstream f(path);
    if (!f) throw Error(std::string("cannot open ") + path);
    std::string line;
    std::vector<U64> out;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        View s = trim(line);
        if (library && s == "-1" && out.empty()) {
            if (std::getline(f, line) || !f.eof() || f.bad()) throw Error("-1 must stand alone");
            return {};
        }
        if (out.size() >= limit || s.empty()) throw Error(std::string("invalid row in ") + path);
        U64 v;
        auto end = s.data() + s.size();
        if (library) v = count_field(s.data(), end);
        else {
            auto r = std::from_chars(s.data(), end, v);
            if (r.ec != std::errc{} || r.ptr != end) throw Error("invalid gene index");
        }
        out.push_back(v);
    }
    if (f.bad() || !f.eof() || (library && out.size() != limit)) throw Error("incomplete table");
    return out;
}

template<class T> void write_file(const std::string& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(T)));
    f.close();
    if (!f) throw Error("write failed for " + path);
}

int main(int argc, char** argv) {
    Lines lines;
    try {
        const bool fixture = argc == 2 && View(argv[1]) == "--fixture";
        if (!fixture && argc != 4) throw Error("usage: sanger_reader genes.txt libraries.txt output.u32 | --fixture");
        const U32 rows = fixture ? 3 : 713403, cols = fixture ? 5 : 23537;
        const U32 entries = fixture ? 7 : 1466970838;
        const U32 one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) != 1) throw Error("little-endian host required");
        auto genes = fixture ? std::vector<U64>{5, 2} : table(argv[1], false, 2048);
        auto expected = fixture ? std::vector<U64>{19, 4294967296ULL, 10} : table(argv[2], true, rows);
        const std::size_t width = genes.size();
        if (!fixture && width != 64 && width != 2048) throw Error("panel must have 64 or 2048 columns");
        std::vector<int> dst(cols + 1, -1);
        for (std::size_t j = 0; j < width; ++j) {
            U64 g = genes[j];
            if (!g || g > cols || dst[g] != -1) throw Error("invalid or repeated panel column");
            dst[g] = int(j);
        }
        View s;
        if (!lines.next(s) || trim(s) != "%%MatrixMarket matrix coordinate real general")
            throw Error("wrong Matrix Market banner");
        do {
            if (!lines.next(s)) throw Error("missing dimensions");
            s = trim(s);
        } while (!s.empty() && s.front() == '%');
        const char* p = s.data();
        const char* end = p + s.size();
        if (index_field(p, end) != rows || index_field(p, end) != cols || View(p, end - p) != std::to_string(entries))
            throw Error("unexpected dimensions or entry count");

        std::vector<U32> panel(rows * width);
        std::vector<U64> seen((panel.size() + 63) / 64), libs(rows), sums(2 * cols);
        for (U32 i = 0; i < entries; ++i) {
            if (!lines.next(s)) throw Error("truncated matrix");
            s = trim(s);
            p = s.data();
            end = p + s.size();
            U32 r = index_field(p, end);
            U32 c = index_field(p, end);
            if (!r || r > rows || !c || c > cols) throw Error("coordinate out of range");
            U64 v = count_field(p, end);
            U64& lib = libs[r - 1];
            U64& total = sums[2 * (c - 1)];
            if (v > UINT64_MAX - lib || v > UINT64_MAX - total) throw Error("total overflow");
            lib += v;
            total += v;
            sums[2 * (c - 1) + 1] += (v != 0);
            if (dst[c] < 0) continue;
            if (v > UINT32_MAX) throw Error("panel count exceeds uint32");
            std::size_t k = (r - 1) * width + std::size_t(dst[c]);
            U64 bit = U64(1) << (k % 64);
            if (seen[k / 64] & bit) throw Error("duplicate panel coordinate");
            seen[k / 64] |= bit;
            panel[k] = U32(v);
        }
        while (lines.next(s)) if (!trim(s).empty()) throw Error("extra matrix data");
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (expected[i] != libs[i]) throw Error("library mismatch at row " + std::to_string(i + 1));
        if (fixture) {
            if (panel != std::vector<U32>{3, 12, 0, 0, 0, 9} ||
                sums != std::vector<U64>{4294967300ULL, 2, 21, 2, 0, 0, 1, 1, 3, 1})
                throw Error("fixture mismatch");
            std::puts("fixture passed");
        } else {
            const std::string path(argv[3]);
            write_file(path + ".cols", sums);
            write_file(path + ".libs", libs);
            write_file(path, panel);
            std::printf("%u cells, %u genes, %u entries, %zu panel genes, libraries %s\n",
                        rows, cols, entries, width, expected.empty() ? "unchecked" : "matched");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sanger_reader at line %llu: %s\n",
                     static_cast<unsigned long long>(lines.number), e.what());
        return 1;
    }
}
