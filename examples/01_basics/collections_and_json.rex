-- collections_and_json.rex: Arrays, maps, structural equality, strings, and JSON.
-- Runs on `rex run` (uses `try`/`catch` for the invalid-JSON demos at the bottom).

-- Arrays
var nums: array<i64> = [10, 20, 30]
push(nums, 40)
let popped = pop(nums)
let combined = concat(nums, slice([1, 2, 3, 4], 1, 3))
print("popped:", popped, "combined:", combined, "len:", len(combined))

-- Maps (string keys)
var cfg: map<str, any> = {"lr": 0.01, "epochs": 50, "optimizer": "adam"}
cfg["seed"] = 42
print("has lr:", map_has(cfg, "lr"), "keys:", map_keys(cfg))

-- Structural equality compares values deeply (independent of map insertion order)
print("arrays equal:", [1, [2, 3]] == [1, [2, 3]])
print("maps equal:", {"a": 1, "b": 2} == {"b": 2, "a": 1})

-- JSON: integral floats retain `.0`; UTF-16 surrogate pairs decode to valid UTF-8
let encoded = json_stringify({"version": 1, "ratio": 1.0, "active": true})
print("encoded:", encoded)

let decoded = json_parse(encoded)
print("version type:", type_of(decoded["version"]), "ratio type:", type_of(decoded["ratio"]))

let emoji = json_parse("\"\\ud83d\\ude00\"")
print("emoji bytes:", len(emoji), "matches literal:", emoji == "😀")

-- Descriptive errors on malformed / overflowing JSON
try {
    let huge = json_parse("1e400")
    print(huge)
} catch e {
    print("overflow error:", e)
}

try {
    let bad = json_parse("\"\\ud800\"")
    print(bad)
} catch e {
    print("surrogate error:", e)
}
