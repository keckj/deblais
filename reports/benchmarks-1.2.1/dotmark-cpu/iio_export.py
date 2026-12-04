"""Add sparse plan export to the authors' benchmark executable; preserve the solve."""
import sys
from pathlib import Path
p=Path(sys.argv[1])/'src/Matryoshka.cpp'
s=p.read_text()
marker='        if(l + 1 < tprob_data_ptrs.size())\n            sol_sptr = tspx.getSolutionArcs(true, true);'
extra='''
        if (l + 1 == tprob_data_ptrs.size()) {
            std::ofstream plan("transport.tsv");
            plan << std::setprecision(17);
            auto arcs = tspx.getSolutionArcs(false, false);
            auto basis = tspx.getBasis();
            for (auto arc : *arcs) {
                auto i = arc.first, j = arc.second;
                auto w = basis->get(static_cast<unsigned long long>(i)*curr_tpdata_sptr->n + j);
                if (w > 0) {
                    if (curr_tpdata_sptr->reduced) {
                        i = curr_tpdata_sptr->sources_map[i];
                        j = curr_tpdata_sptr->destinations_map[j];
                        if (curr_tpdata_sptr->swapped) std::swap(i,j);
                    }
                    plan << i << ' ' << j << ' ' << w << '\\n';
                }
            }
        }
'''
if extra not in s:
    assert s.count(marker)==1
    p.write_text("#include <fstream>\n"+s.replace(marker,extra+marker))
