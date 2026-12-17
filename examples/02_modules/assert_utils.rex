-- assert_utils.rex: Tiny reusable assertion helper for testing & experiments.
-- Uses a plain map to track suite state, so it works on both `rex run` and `rex vm`.

fn new_suite(name: str) -> map<str, any> {
    return {"name": name, "passed": 0, "failed": 0}
}

fn assert_true(suite: map<str, any>, cond: bool, label: str) -> bool {
    if cond {
        suite["passed"] = suite["passed"] + 1
        print("[PASS]", label)
        return true
    }
    suite["failed"] = suite["failed"] + 1
    print("[FAIL]", label)
    return false
}

fn assert_eq(suite: map<str, any>, actual, expected, label: str) -> bool {
    if actual == expected {
        suite["passed"] = suite["passed"] + 1
        print("[PASS]", label)
        return true
    }
    suite["failed"] = suite["failed"] + 1
    print("[FAIL]", label, "| got:", actual, "| expected:", expected)
    return false
}

fn assert_ne(suite: map<str, any>, actual, unexpected, label: str) -> bool {
    if actual != unexpected {
        suite["passed"] = suite["passed"] + 1
        print("[PASS]", label)
        return true
    }
    suite["failed"] = suite["failed"] + 1
    print("[FAIL]", label, "| unexpectedly equal to:", unexpected)
    return false
}

fn assert_near(suite: map<str, any>, actual: f64, expected: f64, eps: f64, label: str) -> bool {
    if abs(actual - expected) <= eps {
        suite["passed"] = suite["passed"] + 1
        print("[PASS]", label)
        return true
    }
    suite["failed"] = suite["failed"] + 1
    print("[FAIL]", label, "| got:", actual, "| expected:", expected, "+/-", eps)
    return false
}

fn suite_summary(suite: map<str, any>) -> i64 {
    let p = suite["passed"]
    let f = suite["failed"]
    print("===", suite["name"], ":", p, "passed,", f, "failed ===")
    return f
}
