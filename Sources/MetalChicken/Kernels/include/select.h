// Top-k / argmax tie rule (CLAUDE.md determinism): the larger value wins,
// equal values go to the lower index, so every node picks the same.
static inline bool better(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

// As `better`, and a NaN never wins (the sampler: a NaN logit must not
// become a token while a number is available).
static inline bool better_skip_nan(float v, uint i, float bv, uint bi) {
    if (isnan(v)) return false;
    if (isnan(bv)) return true;
    return better(v, i, bv, bi);
}
