// Accumulate the author's cell-by-gene Matrix Market stream in donor bags.
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

std::vector<int> read_index(const char* name) {
    std::ifstream stream(name);
    if (!stream) throw std::runtime_error(name);
    std::vector<int> result;
    for (int i; stream >> i;) result.push_back(i);
    return result;
}

int main() {
    const auto cells=read_index("cell.index"), genes=read_index("gene.index");
    const int groups=1+*std::max_element(cells.begin(), cells.end());
    const int panel=1+*std::max_element(genes.begin(), genes.end());
    std::vector<double> sum(static_cast<size_t>(groups)*panel), library(cells.size());
    char line[384];
    long long entries=0;
    int ncell=0, ngene=0;
    while (std::fgets(line,sizeof(line),stdin)) {
        if(line[0]=='%') continue;
        if(std::sscanf(line,"%d %d %lld",&ncell,&ngene,&entries)!=3) return 1;
        break;
    }
    if(ncell!=static_cast<int>(cells.size()) || ngene!=static_cast<int>(genes.size())) return 2;
    long long count=0;
    while(std::fgets(line,sizeof(line),stdin)) {
        char* end;
        int row=std::strtol(line,&end,10)-1;
        int col=std::strtol(end,&end,10)-1;
        const double value=std::strtod(end,&end);
        if(row<0 || row>=ncell || col<0 || col>=ngene || value<0) return 3;
        library[row]+=value;
        const int dst=cells[row], gene=genes[col];
        if(dst>=0 && gene>=0) sum[static_cast<size_t>(dst)*panel+gene]+=value;
        ++count;
    }
    if(count!=entries) return 4;
    std::ofstream("bag-counts.f64",std::ios::binary).write(
        reinterpret_cast<const char*>(sum.data()),sum.size()*sizeof(double));
    std::ofstream("cell-libraries.f64",std::ios::binary).write(
        reinterpret_cast<const char*>(library.data()),library.size()*sizeof(double));
    std::printf("%d cells, %d features, %lld entries, %d groups, %d panel genes\n",ncell,ngene,count,groups,panel);
}
