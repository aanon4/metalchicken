#include <metal_stdlib>
using namespace metal;

// Reference kernels for Qwen3-Next / Qwen4-style blocks: (1 + w) RMSNorms,
// gated hyper-connections, causal depthwise convolutions with state,
// Gated DeltaNet, indexed (sparse) grouped-query attention and the n-gram
// embedding gate. Activations are float32 [rows, features]; weights are
// float32 or bfloat16. Straightforward on purpose: these are the oracle
// for optimised kernels. Every reduction has a fixed order.

struct LoadF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};
struct LoadBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu_f(float x) { return x * sigmoid_f(x); }
// torch.nn.functional.softplus (beta 1, threshold 20).
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

constant uint kRowThreads = 256;

// Sum over a threadgroup of kRowThreads threads, in a fixed order.
static inline float row_sum(float v, threadgroup float *partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kRowThreads / 32; ++s) total += partial[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// ---- RMSNorm over rows with a weight offset ------------------------------------

struct NormRowsParams {
    uint rows;
    uint dim;
    uint groups;     // the weight has `groups` dim-wide parts; row r uses part r % groups
    uint inStride;
    uint outStride;
    float eps;
    float offset;    // 1 for (1 + w) norms, 0 for plain w
};

// out = x / sqrt(mean(x^2) + eps) * (offset + w). One threadgroup per row.
template <typename L>
kernel void norm_rows(device const float *x               [[buffer(0)]],
                      device const typename L::storage *w [[buffer(1)]],
                      device float *out                   [[buffer(2)]],
                      constant NormRowsParams &p          [[buffer(3)]],
                      uint row  [[threadgroup_position_in_grid]],
                      uint tid  [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[kRowThreads / 32];
    if (row >= p.rows) return;
    device const float *xr = x + row * p.inStride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kRowThreads) ss += xr[i] * xr[i];
    float inv = rsqrt(row_sum(ss, partial, lane, sg) / float(p.dim) + p.eps);
    uint wb = (row % p.groups) * p.dim;
    device float *o = out + row * p.outStride;
    for (uint i = tid; i < p.dim; i += kRowThreads) o[i] = (xr[i] * inv) * (p.offset + L::load(w, wb + i));
}

template [[host_name("norm_rows_f32")]] kernel void norm_rows<LoadF32>(
    device const float *, device const float *, device float *, constant NormRowsParams &, uint, uint, uint, uint);
template [[host_name("norm_rows_bf16")]] kernel void norm_rows<LoadBF16>(
    device const float *, device const ushort *, device float *, constant NormRowsParams &, uint, uint, uint, uint);

// ---- elementwise -----------------------------------------------------------------

// x = silu(x * scale). Grid: count.
kernel void scale_silu(device float *x            [[buffer(0)]],
                       constant float &scale      [[buffer(1)]],
                       constant uint &count       [[buffer(2)]],
                       uint i [[thread_position_in_grid]])
{
    if (i < count) x[i] = silu_f(x[i] * scale);
}

struct MulSigmoidParams { uint rows, cols, xStride, gStride; };

// x[r, c] *= sigmoid(g[r, c]). Grid: (cols, rows).
kernel void mul_sigmoid(device float *x                 [[buffer(0)]],
                        device const float *g           [[buffer(1)]],
                        constant MulSigmoidParams &p    [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    x[gid.y * p.xStride + gid.x] *= sigmoid_f(g[gid.y * p.gStride + gid.x]);
}

// x += a + b. Grid: count.
kernel void add_sum(device float *x            [[buffer(0)]],
                    device const float *a      [[buffer(1)]],
                    device const float *b      [[buffer(2)]],
                    constant uint &count       [[buffer(3)]],
                    uint i [[thread_position_in_grid]])
{
    if (i < count) x[i] += a[i] + b[i];
}

// ---- hyper-connections -------------------------------------------------------------

struct HyperParams { uint tokens, hidden, streams; };

// streams[t, s*h + j] = x[t, j]. Grid: (streams * hidden, tokens).
kernel void hc_expand(device const float *x     [[buffer(0)]],
                      device float *streams     [[buffer(1)]],
                      constant HyperParams &p   [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, t = gid.y;
    if (i >= p.streams * p.hidden || t >= p.tokens) return;
    streams[t * p.streams * p.hidden + i] = x[t * p.hidden + i % p.hidden];
}

// mixed[t, j] = mean over s of sigmoid(up[t, s*h + j]) * xn[t, s*h + j].
// Grid: (hidden, tokens).
kernel void hc_mix(device const float *xn       [[buffer(0)]],
                   device const float *up       [[buffer(1)]],
                   device float *mixed          [[buffer(2)]],
                   constant HyperParams &p      [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.hidden || t >= p.tokens) return;
    uint w = p.streams * p.hidden;
    float acc = 0.0f;
    for (uint s = 0; s < p.streams; ++s) acc += sigmoid_f(up[t * w + s * p.hidden + j]) * xn[t * w + s * p.hidden + j];
    mixed[t * p.hidden + j] = acc / float(p.streams);
}

// streams[t, s*h + j] += y[t, j] * 2 * sigmoid(inject[t, s] / streams).
// Grid: (streams * hidden, tokens).
kernel void hc_write(device float *streams       [[buffer(0)]],
                     device const float *y       [[buffer(1)]],
                     device const float *inject  [[buffer(2)]],
                     constant HyperParams &p     [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, t = gid.y;
    if (i >= p.streams * p.hidden || t >= p.tokens) return;
    uint s = i / p.hidden, j = i % p.hidden;
    float wgt = 2.0f * sigmoid_f(inject[t * p.streams + s] / float(p.streams));
    streams[t * p.streams * p.hidden + i] += y[t * p.hidden + j] * wgt;
}

// ---- causal depthwise convolution with state -----------------------------------------

struct ConvParams {
    uint tokens;
    uint channels;
    uint taps;       // kernel size
    uint dilation;
    uint stateRows;   // (kernel - 1) * dilation previous inputs
};

// out[t, c] = silu(sum_j w[c, j] * in(t - (kernel - 1 - j) * dilation, c)),
// where in(r) is x[r] for r >= 0 and the saved state row stateRows + r
// before that. Grid: (channels, tokens).
template <typename L>
kernel void causal_conv_silu(device const float *x               [[buffer(0)]],
                             device const float *state           [[buffer(1)]],
                             device const typename L::storage *w [[buffer(2)]],
                             device float *out                   [[buffer(3)]],
                             constant ConvParams &p              [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, t = gid.y;
    if (c >= p.channels || t >= p.tokens) return;
    float acc = 0.0f;
    for (uint j = 0; j < p.taps; ++j) {
        int r = int(t) - int((p.taps - 1 - j) * p.dilation);
        float v = r >= 0 ? x[uint(r) * p.channels + c] : state[uint(int(p.stateRows) + r) * p.channels + c];
        acc += L::load(w, c * p.taps + j) * v;
    }
    out[t * p.channels + c] = silu_f(acc);
}

template [[host_name("causal_conv_silu_f32")]] kernel void causal_conv_silu<LoadF32>(
    device const float *, device const float *, device const float *, device float *, constant ConvParams &, uint2);
template [[host_name("causal_conv_silu_bf16")]] kernel void causal_conv_silu<LoadBF16>(
    device const float *, device const float *, device const ushort *, device float *, constant ConvParams &, uint2);

// stateOut = the last stateRows rows of [stateIn; x]. Grid: (channels, stateRows).
kernel void conv_state_update(device const float *x       [[buffer(0)]],
                              device const float *stateIn [[buffer(1)]],
                              device float *stateOut      [[buffer(2)]],
                              constant ConvParams &p      [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, s = gid.y;
    if (c >= p.channels || s >= p.stateRows) return;
    uint r = p.tokens + s;   // row in [stateIn; x]
    stateOut[s * p.channels + c] = r < p.stateRows ? stateIn[r * p.channels + c] : x[(r - p.stateRows) * p.channels + c];
}

// ---- Gated DeltaNet -----------------------------------------------------------------

struct DeltaParams {
    uint tokens;
    uint kHeads;
    uint vHeads;
    uint kDim;       // per head
    uint vDim;       // per head
    uint convDim;    // row width of the conv output: q | k | v
};

// beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias)).
// Grid: (vHeads, tokens).
template <typename L>
kernel void deltanet_gates(device const float *a                   [[buffer(0)]],
                           device const float *b                   [[buffer(1)]],
                           device const typename L::storage *aLog  [[buffer(2)]],
                           device const typename L::storage *dtBias [[buffer(3)]],
                           device float *beta                      [[buffer(4)]],
                           device float *decay                     [[buffer(5)]],
                           constant DeltaParams &p                 [[buffer(6)]],
                           uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, t = gid.y;
    if (h >= p.vHeads || t >= p.tokens) return;
    uint i = t * p.vHeads + h;
    beta[i] = sigmoid_f(b[i]);
    float g = -exp(L::load(aLog, h)) * softplus_f(a[i] + L::load(dtBias, h));
    decay[i] = exp(g);
}

template [[host_name("deltanet_gates_f32")]] kernel void deltanet_gates<LoadF32>(
    device const float *, device const float *, device const float *, device const float *, device float *,
    device float *, constant DeltaParams &, uint2);
template [[host_name("deltanet_gates_bf16")]] kernel void deltanet_gates<LoadBF16>(
    device const float *, device const float *, device const ushort *, device const ushort *, device float *,
    device float *, constant DeltaParams &, uint2);

// L2-normalises q (then scales it by kDim^-0.5) and k of each key head from
// the conv output. One simdgroup per (key head, token).
kernel void deltanet_qk_norm(device const float *conv     [[buffer(0)]],
                             device float *qn             [[buffer(1)]],
                             device float *kn             [[buffer(2)]],
                             constant DeltaParams &p      [[buffer(3)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    uint h = tg.x, t = tg.y;
    if (h >= p.kHeads || t >= p.tokens) return;
    uint keyDim = p.kHeads * p.kDim;
    device const float *q = conv + t * p.convDim + h * p.kDim;
    device const float *k = q + keyDim;
    float sq = 0.0f, sk = 0.0f;
    for (uint i = lane; i < p.kDim; i += 32) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
    float iq = rsqrt(simd_sum(sq) + 1e-6f), ik = rsqrt(simd_sum(sk) + 1e-6f);
    float scale = rsqrt(float(p.kDim));
    device float *qo = qn + (t * p.kHeads + h) * p.kDim;
    device float *ko = kn + (t * p.kHeads + h) * p.kDim;
    for (uint i = lane; i < p.kDim; i += 32) { qo[i] = (q[i] * iq) * scale; ko[i] = k[i] * ik; }
}

// The gated delta rule, one token after another. State S[vHead] is
// [kDim, vDim]; column j only ever mixes with itself, so one thread owns
// one column: it copies the column from stateIn to stateOut and updates it
// there:  S *= decay;  delta = (v - S^T k) * beta;  S += k delta^T;
// out = S^T q. Value head h reads key head h / (vHeads / kHeads).
// Grid: (vDim, vHeads).
kernel void deltanet_recurrent(device const float *qn       [[buffer(0)]],
                               device const float *kn       [[buffer(1)]],
                               device const float *conv     [[buffer(2)]],
                               device const float *beta     [[buffer(3)]],
                               device const float *decay    [[buffer(4)]],
                               device const float *stateIn  [[buffer(5)]],
                               device float *stateOut       [[buffer(6)]],
                               device float *core           [[buffer(7)]],
                               constant DeltaParams &p      [[buffer(8)]],
                               uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, h = gid.y;
    if (j >= p.vDim || h >= p.vHeads) return;
    uint kh = h / (p.vHeads / p.kHeads);
    uint base = h * p.kDim * p.vDim;
    device float *S = stateOut + base;
    for (uint i = 0; i < p.kDim; ++i) S[i * p.vDim + j] = stateIn[base + i * p.vDim + j];
    uint vOff = 2 * p.kHeads * p.kDim + h * p.vDim + j;
    for (uint t = 0; t < p.tokens; ++t) {
        device const float *k = kn + (t * p.kHeads + kh) * p.kDim;
        device const float *q = qn + (t * p.kHeads + kh) * p.kDim;
        float d = decay[t * p.vHeads + h];
        float mem = 0.0f;
        for (uint i = 0; i < p.kDim; ++i) {
            float s = S[i * p.vDim + j] * d;
            S[i * p.vDim + j] = s;
            mem += s * k[i];
        }
        float delta = (conv[t * p.convDim + vOff] - mem) * beta[t * p.vHeads + h];
        float o = 0.0f;
        for (uint i = 0; i < p.kDim; ++i) {
            float s = S[i * p.vDim + j] + k[i] * delta;
            S[i * p.vDim + j] = s;
            o += s * q[i];
        }
        core[(t * p.vHeads + h) * p.vDim + j] = o;
    }
}

// ---- indexed (sparse) attention ---------------------------------------------------------

struct CompressParams {
    uint firstGroup;
    uint groups;      // groups to compress, from firstGroup
    uint ratio;       // positions per group
    uint dim;
    uint ropeDim;     // half-split rope on the first ropeDim dims
    float eps;
    float offset;     // norm weight offset
};

// Compressed indexer key of group g: mean of the raw keys at positions
// g*ratio ..< (g+1)*ratio, RMSNorm (offset + w), rope at position g*ratio.
// One threadgroup (kRowThreads) per group.
template <typename L>
kernel void qsa_compress(device const float *rawK               [[buffer(0)]],
                         device const typename L::storage *w    [[buffer(1)]],
                         device const float *invFreq            [[buffer(2)]],
                         device float *keys                     [[buffer(3)]],
                         constant CompressParams &p             [[buffer(4)]],
                         uint gi   [[threadgroup_position_in_grid]],
                         uint tid  [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[kRowThreads / 32];
    threadgroup float normed[512];
    if (gi >= p.groups) return;
    uint g = p.firstGroup + gi;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kRowThreads) {
        float acc = 0.0f;
        for (uint m = 0; m < p.ratio; ++m) acc += rawK[(g * p.ratio + m) * p.dim + i];
        float mean = acc / float(p.ratio);
        normed[i] = mean;
        ss += mean * mean;
    }
    float inv = rsqrt(row_sum(ss, partial, lane, sg) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += kRowThreads) normed[i] = (normed[i] * inv) * (p.offset + L::load(w, i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_ = p.ropeDim / 2;
    float pos = float(g * p.ratio);
    device float *out = keys + g * p.dim;
    for (uint i = tid; i < p.dim; i += kRowThreads) {
        if (i < p.ropeDim) {
            uint f = i % half_;
            float angle = pos * invFreq[f], c = cos(angle), s = sin(angle);
            out[i] = i < half_ ? normed[i] * c - normed[i + half_] * s : normed[i] * c + normed[i - half_] * s;
        } else {
            out[i] = normed[i];
        }
    }
}

template [[host_name("qsa_compress_f32")]] kernel void qsa_compress<LoadF32>(
    device const float *, device const float *, device const float *, device float *, constant CompressParams &,
    uint, uint, uint, uint);
template [[host_name("qsa_compress_bf16")]] kernel void qsa_compress<LoadBF16>(
    device const float *, device const ushort *, device const float *, device float *, constant CompressParams &,
    uint, uint, uint, uint);

struct ScoreParams {
    uint tokens;
    uint heads;       // indexer query heads
    uint dim;
    uint ratio;
    uint groups;      // groups scored per token (row width of scores)
    uint startPos;    // position of token 0
    float scale;      // dim^-0.5
};

// scores[t, g] = scale * sum_h relu(q[t, h] . key[g]) for complete groups
// (g < (pos + 1) / ratio), else -inf. One simdgroup per (group, token).
kernel void qsa_scores(device const float *q      [[buffer(0)]],
                       device const float *keys   [[buffer(1)]],
                       device float *scores       [[buffer(2)]],
                       constant ScoreParams &p    [[buffer(3)]],
                       uint2 tg  [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]])
{
    uint g = tg.x, t = tg.y;
    if (g >= p.groups || t >= p.tokens) return;
    uint complete = (p.startPos + t + 1) / p.ratio;
    if (g >= complete) { if (lane == 0) scores[t * p.groups + g] = -INFINITY; return; }
    float acc = 0.0f;
    for (uint h = 0; h < p.heads; ++h) {
        device const float *qh = q + (t * p.heads + h) * p.dim;
        float d = 0.0f;
        for (uint i = lane; i < p.dim; i += 32) d += qh[i] * keys[g * p.dim + i];
        acc += max(simd_sum(d), 0.0f);
    }
    if (lane == 0) scores[t * p.groups + g] = acc * p.scale;
}

struct SelectParams {
    uint tokens;
    uint groups;
    uint budgetGroups;
    uint startPos;
    uint ratio;
};

// selected[t, g] = 1 for the budgetGroups highest-scoring complete groups
// (the lowest index wins ties): g is chosen when fewer than budgetGroups
// complete groups beat it. Grid: (groups, tokens).
kernel void qsa_select(device const float *scores [[buffer(0)]],
                       device uchar *selected     [[buffer(1)]],
                       constant SelectParams &p   [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint g = gid.x, t = gid.y;
    if (g >= p.groups || t >= p.tokens) return;
    uint complete = min((p.startPos + t + 1) / p.ratio, p.groups);
    uchar sel = 0;
    if (g < complete) {
        float s = scores[t * p.groups + g];
        uint beaten = 0;
        for (uint o = 0; o < complete && beaten < p.budgetGroups; ++o) {
            float so = scores[t * p.groups + o];
            beaten += (so > s || (so == s && o < g)) ? 1 : 0;
        }
        sel = beaten < p.budgetGroups ? 1 : 0;
    }
    selected[t * p.groups + g] = sel;
}

struct QSAParams {
    uint tokens;
    uint heads;
    uint kvHeads;
    uint headDim;
    uint startPos;
    uint ratio;          // indexer group size (positions)
    uint hasIndexer;     // 0: every earlier position
    uint groups;         // row width of `selected`
    float scale;
};

constant uint kQSAMaxDimPerLane = 16;   // headDim <= 512

// out[t, h*hd + d] = softmax-weighted sum of v over the positions token t
// attends to: every position <= its own when there is no indexer, else
// those in selected groups plus the unfinished group. Online softmax in
// position order. One simdgroup per (head, token); lane i owns dims
// i, i + 32, ...
kernel void qsa_attention(device const float *q          [[buffer(0)]],
                          device const float *kCache     [[buffer(1)]],
                          device const float *vCache     [[buffer(2)]],
                          device const uchar *selected   [[buffer(3)]],
                          device float *out              [[buffer(4)]],
                          constant QSAParams &p          [[buffer(5)]],
                          uint2 tg  [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]])
{
    uint h = tg.x, t = tg.y;
    if (h >= p.heads || t >= p.tokens) return;
    uint kv = h / (p.heads / p.kvHeads);
    uint pos = p.startPos + t;
    uint complete = (pos + 1) / p.ratio;
    uint per = (p.headDim + 31) / 32;
    float qv[kQSAMaxDimPerLane], acc[kQSAMaxDimPerLane];
    device const float *qh = q + (t * p.heads + h) * p.headDim;
    for (uint m = 0; m < per; ++m) {
        uint d = lane + 32 * m;
        qv[m] = d < p.headDim ? qh[d] : 0.0f;
        acc[m] = 0.0f;
    }
    float runMax = -INFINITY, runSum = 0.0f;
    uint row = p.kvHeads * p.headDim;
    for (uint j = 0; j <= pos; ++j) {
        if (p.hasIndexer) {
            uint g = j / p.ratio;
            if (g < complete && selected[t * p.groups + g] == 0) continue;
        }
        device const float *k = kCache + j * row + kv * p.headDim;
        float d = 0.0f;
        for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) d += qv[m] * k[e]; }
        float s = simd_sum(d) * p.scale;
        float newMax = max(runMax, s);
        float corr = exp(runMax - newMax), w = exp(s - newMax);
        runSum = runSum * corr + w;
        device const float *v = vCache + j * row + kv * p.headDim;
        for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) acc[m] = acc[m] * corr + w * v[e]; }
        runMax = newMax;
    }
    device float *o = out + (t * p.heads + h) * p.headDim;
    for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) o[e] = acc[m] / runSum; }
}

// ---- n-gram embedding gate ------------------------------------------------------------

// gate[t, s] = key[t, s, :] . query[t, s, :] / sqrt(h), then signed sqrt;
// gv[t, s*h + j] = sigmoid(gate) * value[t, j]. One simdgroup per (stream, token).
kernel void ple_gate(device const float *key     [[buffer(0)]],
                     device const float *query   [[buffer(1)]],
                     device const float *value   [[buffer(2)]],
                     device float *gv            [[buffer(3)]],
                     constant HyperParams &p     [[buffer(4)]],
                     uint2 tg  [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]])
{
    uint s = tg.x, t = tg.y;
    if (s >= p.streams || t >= p.tokens) return;
    uint off = t * p.streams * p.hidden + s * p.hidden;
    float d = 0.0f;
    for (uint j = lane; j < p.hidden; j += 32) d += key[off + j] * query[off + j];
    float g = simd_sum(d) / sqrt(float(p.hidden));
    g = sqrt(max(abs(g), 1e-6f)) * sign(g);
    float sg = sigmoid_f(g);
    for (uint j = lane; j < p.hidden; j += 32) gv[off + j] = sg * value[t * p.hidden + j];
}
