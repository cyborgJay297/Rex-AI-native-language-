-- REX v1.0.0 — Language Foundation Example
-- Demonstrates structs, enums, match/case, try/catch/throw, break/continue, and stdlib.

struct Sample {
  id: i64,
  score: f64
}

enum Status {
  Ready,
  Training,
  Converged
}

fn describe_status(s: Status) -> str {
  match s {
    case Status.Ready => { return "ready" }
    case Status.Training => { return "training" }
    case Status.Converged => { return "converged" }
  }
  return "unknown"
}

let s = Sample { id: 1, score: 0.96 }
let st = Status.Converged
print("Sample", s.id, "score:", s.score, "status:", describe_status(st))

-- Loop control with break and continue
var acc = 0
for i in range(0, 10) {
  if i % 2 == 0 { continue }
  if i > 7 { break }
  acc = acc + i
}
print("Odd sum <= 7:", acc)

-- Error handling with try/catch/throw
try {
  throw "simulated validation error"
} catch err {
  print("Caught error:", err)
}

-- Collection and string utilities
let tags = ["ai", "tensor"]
push(tags, "rex")
let parsed = str_split(str_trim("  alpha,beta,gamma  "), ",")
print("Tags:", tags, "Parsed[1]:", parsed[1])
