-- dtypes_and_broadcasting.rex: Tensor dtypes, bool masks, masked_fill, promotion & overflow checks.
-- Runs on `rex run` (uses `try`/`catch` to show checked integer overflow).

-- 1. All integer & bool dtype annotations
let t_u8: tensor<u8>[2] = tensor_from([1, 255], "u8")
let t_i16: tensor<i16>[2] = tensor_from([-300, 300], "i16")
let t_u16: tensor<u16>[2] = tensor_from([0, 65000], "u16")
let t_u32: tensor<u32>[2] = tensor_from([10, 20], "u32")
let t_u64: tensor<u64>[2] = tensor_from([100, 200], "u64")
let t_bool: tensor<bool>[3] = tensor_from([true, false, true])
print("dtypes:", dtype(t_u8), dtype(t_i16), dtype(t_u16), dtype(t_u32), dtype(t_u64), dtype(t_bool))

-- 2. Broadcasting & masked_fill (1-D [3] mask broadcasts across [2, 3])
let scores = tensor_from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
let masked = masked_fill(scores, t_bool, -1.0)
print("masked:", masked)
print("masked matches expected:", masked == tensor_from([[-1.0, 2.0, -1.0], [-1.0, 5.0, -1.0]]))

-- 3. Stack & concatenate
let r1 = tensor_from([[1.0, 2.0]])
let r2 = tensor_from([[3.0, 4.0]])
print("cat axis 0:", shape(tensor_cat([r1, r2], 0)), "cat axis 1:", shape(tensor_cat([r1, r2], 1)))
print("stack axis 0:", shape(tensor_stack([r1, r2], 0)))

-- 4. Safe mixed promotion: int + f16 promotes to f32 (i32) or f64 (i64) — never inf
let big = tensor_from([1000000], "i64")
let half = tensor_from([1.0], "f16")
print("i64 + f16 ->", dtype(big + half), big + half)
let med = tensor_from([100], "i32") + tensor_from([1.5], "f16")
print("i32 + f16 ->", dtype(med), med)

-- 5. Checked integer tensor overflow (errors instead of silently wrapping)
try {
    print(tensor_from([127], "i8") + tensor_from([1], "i8"))
} catch e {
    print("i8 overflow caught:", e)
}

try {
    print(tensor_from([1], "u8") - tensor_from([2], "u8"))
} catch e {
    print("u8 underflow caught:", e)
}
