"""Copy drafts on a CPU: the words never change, edits are followed, and another chat is noticed."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]

CODE = r"""
#include "spark_copy_draft.h"
#include <cassert>
#include <cstdio>
#include <random>
using bloodengine::spark::CopyDraft;
using Ids = std::vector<int32_t>;

struct Run { Ids words; unsigned checks = 0, copies = 0, wrong = 0; };

// `target` is what the model would write. Without a copy a check yields one word.
static Run write(CopyDraft& c, Ids hist, const Ids& target, unsigned rows) {
    Run r;
    size_t at = 0;
    hist.push_back(target[at++]);
    r.words.push_back(hist.back());
    while (at < target.size()) {
        Ids d;
        const unsigned room = unsigned(target.size() - at) - 1u;
        unsigned acc = 0;
        if (c.propose(hist, rows, room, d)) {
            assert(!d.empty() && d.size() < rows && d.size() <= room);
            while (acc < d.size() && d[acc] == target[at + acc]) ++acc;
            c.observe(acc);
            ++r.copies;
            r.wrong += unsigned(d.size()) - acc;
        }
        for (unsigned i = 0; i <= acc; ++i) { hist.push_back(target[at]); r.words.push_back(target[at++]); }
        ++r.checks;
    }
    return r;
}

int main() {
    std::mt19937 rng(7);
    auto text = [&](size_t n, int vocab) { Ids t(n); for (auto& x : t) x = int(rng() % vocab); return t; };
    Ids file = text(2000, 50000);
    for (unsigned rows : {8u, 11u, 16u}) {
        // One word replaced, three put in, two taken out.
        Ids edited = file;
        edited[400] = 60001;
        edited.insert(edited.begin() + 900, {60002, 60003, 60004});
        edited.erase(edited.begin() + 1500, edited.begin() + 1502);
        CopyDraft c;
        Run r = write(c, file, edited, rows);
        assert(r.words == edited);
        const unsigned ideal = unsigned(edited.size() / rows);
        printf("edit, %u rows: %zu words in %u checks (at best %u), %u wrong\n", rows, edited.size(), r.checks, ideal, r.wrong);
        assert(r.checks < ideal + 60);

        // The same object, now another chat of the same length or longer.
        Ids other = text(2600, 50000);
        Run s = write(c, other, other, rows);
        assert(s.words == other && s.checks < other.size() / rows + 40);

        // New text has nothing to copy.
        CopyDraft n;
        Ids fresh = text(2000, 50000);
        Run f = write(n, file, fresh, rows);
        assert(f.words == fresh && f.copies == 0);

        // Repeats that keep breaking off: still the right words, and few wasted guesses.
        CopyDraft m;
        Ids src, want;
        for (int i = 0; i < 80; ++i) {
            Ids head = text(14, 50000);
            src.insert(src.end(), head.begin(), head.end());
            want.insert(want.end(), head.begin(), head.end());
            for (int j = 0; j < 20; ++j) { src.push_back(int(rng() % 50000)); want.push_back(int(rng() % 50000)); }
        }
        Run b = write(m, src, want, rows);
        assert(b.words == want);
        printf("broken repeats, %u rows: %u copies, %u wrong in %zu words\n", rows, b.copies, b.wrong, want.size());
        assert(b.wrong < want.size() / 2);

        // Two ranks with the same words pick the same drafts.
        CopyDraft a0, a1;
        Ids h = file, d0, d1;
        for (size_t i = 0; i < 300; ++i) {
            h.push_back(edited[i]);
            const bool p0 = a0.propose(h, rows, 99, d0), p1 = a1.propose(h, rows, 99, d1);
            assert(p0 == p1 && d0 == d1);
            a0.observe(unsigned(i % 5)); a1.observe(unsigned(i % 5));
        }
    }
    // Edges: short chats, no room, and a chat that was cut back.
    CopyDraft e;
    Ids d;
    for (size_t n = 0; n < 30; ++n) { Ids h(n, 5); e.propose(h, 16, 9, d); assert(d.size() <= 9); e.observe(0); }
    assert(!e.propose(Ids(50, 5), 16, 0, d) && !e.propose(Ids(50, 5), 1, 9, d));
    e.propose(Ids(50, 5), 16, 9, d);
    e.propose(Ids(20, 6), 16, 9, d);
    for (int x : d) assert(x == 6);
    puts("PASS");
}
"""

# The engine must not keep a narrower limit anywhere on the way of a 16-row check.
src = (ROOT / "spark/spark_frontier_ds41.cuh").read_text()
verify = src[src.index("void save_verify_snapshot("):src.index("bool verify_and_commit(")]
assert "kDsparkMaxBlk" not in verify, "an 8-row limit is left in the check"
assert verify.count("kVerifyMaxRows") >= 6

with TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "t.cpp").write_text(CODE)
    subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
                    f"-I{ROOT / 'spark'}", str(tmp / "t.cpp"), "-o", str(tmp / "t")], check=True)
    run = subprocess.run([str(tmp / "t")], capture_output=True, text=True)
    print(run.stdout + run.stderr, end="")
    assert run.returncode == 0
