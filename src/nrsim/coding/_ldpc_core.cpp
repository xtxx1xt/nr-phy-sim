// Layered min-sum decoders for the lifted base graphs of 38.212: the C++ twins of the NumPy loop in ldpc.py, in
// floating point (decode_min_sum) and in fixed point (decode_fixed, below).
//
// The floating-point decoder must return the same doubles as NumPy bit for bit, so it performs the same IEEE
// operations in the same order, and setup.py compiles this file with -ffp-contract=off and without -ffast-math: a
// fused multiply-add or a reordered sum would round differently. What is different is only the way through memory:
//
//   * One code word at a time. Its posteriors and messages stay in the L1/L2 cache through all iterations,
//     where the NumPy version walks through a whole batch for each operation.
//   * No index arrays. A block shifted by P reads posteriors P..Z-1, then 0..P-1: two contiguous runs that
//     the compiler turns into SIMD code. The Z_c checks of a layer are the SIMD lanes, as in hardware.
//   * No temporaries: all buffers are allocated once per call.
//
// All variants are one formula, |R| = max(alpha * min|Q| - beta, 0): nms (alpha, 0), oms (1, beta), ms (1, 0).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

struct Graph {
    int z;                       // lifting size Z_c
    int n_layers;                // base graph rows
    const std::int32_t* ptr;     // the edges of layer i are ptr[i] .. ptr[i + 1] - 1
    const std::int32_t* col;     // base graph column of each edge
    const std::int32_t* shift;   // cyclic shift of each edge, 0 <= shift < z
};

int max_degree(const Graph& g) {
    int d = 0;
    for (int i = 0; i < g.n_layers; ++i) d = std::max(d, g.ptr[i + 1] - g.ptr[i]);
    return d;
}

struct Rule {
    double alpha, beta, clip;
};

struct Workspace {
    std::vector<double> r;       // check-to-variable messages, (edges, z)
    std::vector<double> q;       // variable-to-check messages of one layer, (max degree, z)
    std::vector<double> m1, m2;  // smallest and second smallest |q| per check
    std::vector<std::uint64_t> neg;  // sign of the product of all inputs per check: kSignBit or 0
    std::vector<std::uint8_t> hard, syn;

    Workspace(const Graph& g, int n_cols) {
        const std::size_t z = g.z;
        r.resize(g.ptr[g.n_layers] * z);
        q.resize(max_degree(g) * z);
        m1.resize(z), m2.resize(z), neg.resize(z), syn.resize(z);
        hard.resize(n_cols * z);
    }
};

// Signs are kept as the sign bit of a double, so that multiplying them is an XOR. The test for "negative" is
// q < 0 as in NumPy, not the sign bit itself: the two differ for -0.0.
constexpr std::uint64_t kSignBit = std::uint64_t{1} << 63;

inline double flip_sign(double m, std::uint64_t sign) {
    std::uint64_t bits;
    std::memcpy(&bits, &m, sizeof bits);
    bits ^= sign;
    std::memcpy(&m, &bits, sizeof m);
    return m;
}

// q[k] = p[(k + s) mod z] - r[k]
inline void gather(const double* __restrict p, const double* __restrict r, double* __restrict q, int s, int z) {
    for (int k = 0; k < z - s; ++k) q[k] = p[k + s] - r[k];
    for (int k = z - s; k < z; ++k) q[k] = p[k + s - z] - r[k];
}

// Running minimum, second minimum and sign product over the edges of a check.
inline void accumulate(const double* __restrict q, double* __restrict m1, double* __restrict m2,
                       std::uint64_t* __restrict neg, int z) {
    for (int k = 0; k < z; ++k) {
        const double a = std::fabs(q[k]);
        const double hi = m1[k] > a ? m1[k] : a;
        m2[k] = m2[k] < hi ? m2[k] : hi;
        m1[k] = m1[k] < a ? m1[k] : a;
        neg[k] ^= q[k] < 0.0 ? kSignBit : 0;
    }
}

// New messages for a run of checks, and the posteriors p they update. m1 is the unscaled minimum: the edge
// that holds it receives s2 (from the second minimum), every other edge s1.
inline void scatter(double* __restrict p, double* __restrict r, const double* __restrict q,
                    const double* __restrict m1, const double* __restrict s1, const double* __restrict s2,
                    const std::uint64_t* __restrict neg, double clip, int n) {
    for (int k = 0; k < n; ++k) {
        // Load both, then select. Written as cond ? s2[k] : s1[k], Apple clang 16 picks the address first and
        // loads through AVX-512 gather instructions, which made the whole decoder 2.5 times slower on an Ice Lake Mac.
        const double other = s1[k], own = s2[k];
        const double m = std::fabs(q[k]) == m1[k] ? own : other;
        const double r_new = flip_sign(m, (q[k] < 0.0 ? kSignBit : 0) ^ neg[k]);
        r[k] = r_new;
        const double sum = q[k] + r_new;
        const double low = sum < -clip ? -clip : sum;
        p[k] = low > clip ? clip : low;
    }
}

void update_layer(const Graph& g, const Rule& rule, int layer, double* post, Workspace& w, double* s1, double* s2) {
    const int z = g.z, first = g.ptr[layer], last = g.ptr[layer + 1];
    std::fill(w.m1.begin(), w.m1.end(), std::numeric_limits<double>::infinity());
    std::fill(w.m2.begin(), w.m2.end(), std::numeric_limits<double>::infinity());
    std::fill(w.neg.begin(), w.neg.end(), 0);
    for (int e = first; e < last; ++e) {
        double* q = w.q.data() + static_cast<std::size_t>(e - first) * z;
        gather(post + static_cast<std::size_t>(g.col[e]) * z, w.r.data() + static_cast<std::size_t>(e) * z, q,
               g.shift[e], z);
        accumulate(q, w.m1.data(), w.m2.data(), w.neg.data(), z);
    }
    for (int k = 0; k < z; ++k) {
        const double a = rule.alpha * w.m1[k] - rule.beta;
        const double b = rule.alpha * w.m2[k] - rule.beta;
        s1[k] = a > 0.0 ? a : 0.0;
        s2[k] = b > 0.0 ? b : 0.0;
    }
    for (int e = first; e < last; ++e) {
        const int s = g.shift[e], head = z - s;
        double* p = post + static_cast<std::size_t>(g.col[e]) * z;
        double* r = w.r.data() + static_cast<std::size_t>(e) * z;
        const double* q = w.q.data() + static_cast<std::size_t>(e - first) * z;
        scatter(p + s, r, q, w.m1.data(), s1, s2, w.neg.data(), rule.clip, head);
        scatter(p, r + head, q + head, w.m1.data() + head, s1 + head, s2 + head, w.neg.data() + head, rule.clip, s);
    }
}

// True if the hard decisions satisfy every parity check. Stops at the first layer that fails.
template <typename T, typename W>
bool checks_hold(const Graph& g, const T* post, W& w) {
    const int z = g.z;
    const std::size_t n = w.hard.size();
    std::uint8_t* hard = w.hard.data();
    std::uint8_t* syn = w.syn.data();
    for (std::size_t v = 0; v < n; ++v) hard[v] = post[v] < T{0};
    for (int i = 0; i < g.n_layers; ++i) {
        std::fill(w.syn.begin(), w.syn.end(), 0);
        for (int e = g.ptr[i]; e < g.ptr[i + 1]; ++e) {
            const std::uint8_t* h = hard + static_cast<std::size_t>(g.col[e]) * z;
            const int s = g.shift[e];
            for (int k = 0; k < z - s; ++k) syn[k] ^= h[k + s];
            for (int k = z - s; k < z; ++k) syn[k] ^= h[k + s - z];
        }
        std::uint8_t any = 0;
        for (int k = 0; k < z; ++k) any |= syn[k];
        if (any) return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ fixed point
//
// The same decoder on integers, as a chip would run it. Posteriors and messages are multiples of one step, held in
// 16-bit integers whatever their nominal width, because that is what the CPU has: the widths appear as the two
// saturation limits. |q| enters the check node saturated at msg_max, the posterior is saturated at post_max. The
// caller has quantised the input. Integer sums are exact, so nothing here depends on compiler flags.

struct FixedRule {
    int alpha16;               // the normalisation factor times 16
    int offset;                // in steps
    std::int16_t msg_max;      // largest message magnitude, 2^(bits - 1) - 1
    std::int16_t post_max;     // largest posterior magnitude

    // Multiply, round to the nearest step (halves down), subtract the offset, not below zero.
    std::int16_t operator()(std::int16_t m) const {
        const int v = ((alpha16 * m + 7) >> 4) - offset;
        return static_cast<std::int16_t>(v > 0 ? v : 0);
    }
};

struct FixedWorkspace {
    std::vector<std::int16_t> r, q, m1, m2, s1, s2;
    std::vector<std::int16_t> neg;       // sign of the product of all inputs per check: -1 (all bits set) or 0
    std::vector<std::uint8_t> hard, syn;

    FixedWorkspace(const Graph& g, int n_cols) {
        const std::size_t z = g.z;
        r.resize(g.ptr[g.n_layers] * z);
        q.resize(max_degree(g) * z);
        for (auto* v : {&m1, &m2, &s1, &s2, &neg}) v->resize(z);
        syn.resize(z), hard.resize(n_cols * z);
    }
};

inline void gather(const std::int16_t* __restrict p, const std::int16_t* __restrict r, std::int16_t* __restrict q,
                   int n) {
    for (int k = 0; k < n; ++k) q[k] = static_cast<std::int16_t>(p[k] - r[k]);
}

inline void accumulate(const std::int16_t* __restrict q, std::int16_t* __restrict m1, std::int16_t* __restrict m2,
                       std::int16_t* __restrict neg, int z) {
    for (int k = 0; k < z; ++k) {
        const std::int16_t sign = q[k] < 0 ? -1 : 0;
        const std::int16_t a = static_cast<std::int16_t>((q[k] ^ sign) - sign);     // |q|
        const std::int16_t hi = m1[k] > a ? m1[k] : a;
        m2[k] = m2[k] < hi ? m2[k] : hi;
        m1[k] = m1[k] < a ? m1[k] : a;
        neg[k] ^= sign;
    }
}

inline void scatter(std::int16_t* __restrict p, std::int16_t* __restrict r, const std::int16_t* __restrict q,
                    const std::int16_t* __restrict m1, const std::int16_t* __restrict s1,
                    const std::int16_t* __restrict s2, const std::int16_t* __restrict neg, std::int16_t post_max,
                    int n) {
    const std::int16_t post_min = static_cast<std::int16_t>(-post_max);
    for (int k = 0; k < n; ++k) {
        const std::int16_t own_sign = q[k] < 0 ? -1 : 0;
        const std::int16_t a = static_cast<std::int16_t>((q[k] ^ own_sign) - own_sign);
        const std::int16_t other = s1[k], own = s2[k];
        const std::int16_t m = a == m1[k] ? own : other;
        const std::int16_t sign = own_sign ^ neg[k];
        const std::int16_t r_new = static_cast<std::int16_t>((m ^ sign) - sign);
        r[k] = r_new;
        const std::int16_t sum = static_cast<std::int16_t>(q[k] + r_new);
        const std::int16_t low = sum < post_min ? post_min : sum;
        p[k] = low > post_max ? post_max : low;
    }
}

void update_layer(const Graph& g, const FixedRule& rule, int layer, std::int16_t* post, FixedWorkspace& w) {
    const int z = g.z, first = g.ptr[layer], last = g.ptr[layer + 1];
    // Starting the two minima at msg_max is what saturates the inputs: no larger value can enter.
    std::fill(w.m1.begin(), w.m1.end(), rule.msg_max);
    std::fill(w.m2.begin(), w.m2.end(), rule.msg_max);
    std::fill(w.neg.begin(), w.neg.end(), std::int16_t{0});
    for (int e = first; e < last; ++e) {
        const int s = g.shift[e], head = z - s;
        const std::int16_t* p = post + static_cast<std::size_t>(g.col[e]) * z;
        const std::int16_t* r = w.r.data() + static_cast<std::size_t>(e) * z;
        std::int16_t* q = w.q.data() + static_cast<std::size_t>(e - first) * z;
        gather(p + s, r, q, head);
        gather(p, r + head, q + head, s);
        accumulate(q, w.m1.data(), w.m2.data(), w.neg.data(), z);
    }
    for (int k = 0; k < z; ++k) w.s1[k] = rule(w.m1[k]), w.s2[k] = rule(w.m2[k]);
    for (int e = first; e < last; ++e) {
        const int s = g.shift[e], head = z - s;
        std::int16_t* p = post + static_cast<std::size_t>(g.col[e]) * z;
        std::int16_t* r = w.r.data() + static_cast<std::size_t>(e) * z;
        const std::int16_t* q = w.q.data() + static_cast<std::size_t>(e - first) * z;
        scatter(p + s, r, q, w.m1.data(), w.s1.data(), w.s2.data(), w.neg.data(), rule.post_max, head);
        scatter(p, r + head, q + head, w.m1.data() + head, w.s1.data() + head, w.s2.data() + head,
                w.neg.data() + head, rule.post_max, s);
    }
}

// ---------------------------------------------------------------------------------------------- Python interface

using IntArray = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;

// Every index used above comes from these arrays, so check them once here: C++ would not notice a bad one.
Graph checked_graph(const py::array& llr, const IntArray& ptr, const IntArray& col, const IntArray& shift, int z) {
    if (llr.ndim() != 2 || ptr.ndim() != 1 || col.ndim() != 1 || shift.ndim() != 1)
        throw std::invalid_argument("llr must be 2-D; ptr, col and shift 1-D");
    if (z < 1 || ptr.size() < 2 || llr.shape(1) % z != 0) throw std::invalid_argument("inconsistent code dimensions");
    const Graph g{z, static_cast<int>(ptr.size() - 1), ptr.data(), col.data(), shift.data()};
    const int n_cols = static_cast<int>(llr.shape(1) / z);
    if (g.ptr[0] != 0 || g.ptr[g.n_layers] != col.size() || col.size() != shift.size())
        throw std::invalid_argument("ptr does not match the edge list");
    for (int i = 0; i < g.n_layers; ++i)
        if (g.ptr[i] > g.ptr[i + 1]) throw std::invalid_argument("ptr must not decrease");
    for (py::ssize_t e = 0; e < col.size(); ++e)
        if (g.col[e] < 0 || g.col[e] >= n_cols || g.shift[e] < 0 || g.shift[e] >= z)
            throw std::invalid_argument("edge outside the parity-check matrix");
    return g;
}

// Decodes every word of llr on its own: iterate(posterior) runs one iteration over all layers.
template <typename T, typename W, typename Iterate>
py::tuple decode_words(const py::array_t<T, py::array::c_style | py::array::forcecast>& llr, const Graph& g,
                       int max_iter, bool early_stop, Iterate iterate) {
    const py::ssize_t n_words = llr.shape(0), n = llr.shape(1);
    py::array_t<T> post({n_words, n});
    py::array_t<bool> valid(n_words);
    py::array_t<std::int64_t> iterations(n_words);
    const T* in = llr.data();
    T* out = post.mutable_data();
    bool* ok = valid.mutable_data();
    std::int64_t* used = iterations.mutable_data();
    {
        py::gil_scoped_release release;       // no Python object is touched in this block
        W w(g, static_cast<int>(n / g.z));
        for (py::ssize_t b = 0; b < n_words; ++b) {
            T* p = out + b * n;
            std::copy(in + b * n, in + (b + 1) * n, p);
            std::fill(w.r.begin(), w.r.end(), T{0});
            ok[b] = false;
            used[b] = max_iter;
            for (int it = 1; it <= max_iter; ++it) {
                iterate(p, w);
                if ((early_stop || it == max_iter) && checks_hold(g, p, w)) {
                    ok[b] = true;
                    used[b] = it;
                    break;
                }
            }
        }
    }
    return py::make_tuple(post, valid, iterations);
}

using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Int16Array = py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>;

py::tuple decode_min_sum(const DoubleArray& llr, const IntArray& ptr, const IntArray& col, const IntArray& shift,
                         int z, int max_iter, double alpha, double beta, double clip, bool early_stop) {
    if (!(alpha >= 0.0)) throw std::invalid_argument("alpha must not be negative");
    const Graph g = checked_graph(llr, ptr, col, shift, z);
    const Rule rule{alpha, beta, clip};
    std::vector<double> s1(z), s2(z);
    return decode_words<double, Workspace>(llr, g, max_iter, early_stop, [&](double* p, Workspace& w) {
        for (int i = 0; i < g.n_layers; ++i) update_layer(g, rule, i, p, w, s1.data(), s2.data());
    });
}

py::tuple decode_fixed(const Int16Array& llr, const IntArray& ptr, const IntArray& col, const IntArray& shift, int z,
                       int max_iter, int alpha16, int offset, int msg_max, int post_max, bool early_stop) {
    if (alpha16 < 0 || alpha16 > 16 || offset < 0) throw std::invalid_argument("need 0 <= alpha <= 1 and offset >= 0");
    // post_max + 2 msg_max is the largest number the decoder forms; it has to fit into 16 bits.
    if (msg_max < 1 || post_max < msg_max || post_max > 32767 - 2 * msg_max)
        throw std::invalid_argument("need 1 <= msg_max <= post_max <= 32767 - 2 msg_max");
    const Graph g = checked_graph(llr, ptr, col, shift, z);
    const std::int16_t* in = llr.data();
    for (py::ssize_t i = 0; i < llr.size(); ++i)
        if (in[i] > post_max || in[i] < -post_max) throw std::invalid_argument("llr exceeds post_max");
    const FixedRule rule{alpha16, offset, static_cast<std::int16_t>(msg_max), static_cast<std::int16_t>(post_max)};
    return decode_words<std::int16_t, FixedWorkspace>(llr, g, max_iter, early_stop,
                                                      [&](std::int16_t* p, FixedWorkspace& w) {
        for (int i = 0; i < g.n_layers; ++i) update_layer(g, rule, i, p, w);
    });
}

}  // namespace

PYBIND11_MODULE(_ldpc_core, m) {
    m.doc() = "C++ core of the layered min-sum LDPC decoder; use nrsim.coding.decode.";
    m.def("decode_min_sum", &decode_min_sum,
          "LLRs (B, n_full) -> (posterior LLRs (B, n_full), valid (B,), iterations (B,)).",
          py::arg("llr"), py::arg("ptr"), py::arg("col"), py::arg("shift"), py::arg("z"), py::arg("max_iter"),
          py::arg("alpha"), py::arg("beta"), py::arg("clip"), py::arg("early_stop"));
    m.def("decode_fixed", &decode_fixed,
          "Quantised LLRs (B, n_full), int16 -> (posteriors (B, n_full), int16; valid (B,); iterations (B,)).",
          py::arg("llr"), py::arg("ptr"), py::arg("col"), py::arg("shift"), py::arg("z"), py::arg("max_iter"),
          py::arg("alpha16"), py::arg("offset"), py::arg("msg_max"), py::arg("post_max"), py::arg("early_stop"));
}
