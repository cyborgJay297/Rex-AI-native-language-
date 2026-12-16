-- REX v4.0.0 — Bytecode VM, CPU/GPU Capability Matrix, Result/Option & Concurrency
const TARGET: i64 = 10

fn sum_to(n: i64) -> i64 {
    var acc: i64 = 0
    var i: i64 = 1
    while (i <= n) {
        acc = acc + i
        i = i + 1
    }
    return acc
}

let cinfo = cpu_info()
print("CPU:", cinfo)

let ch = chan_create(4)
chan_send(ch, "worker_done")
let msg = chan_recv(ch)

let at = atomic_create(100)
let after = atomic_add(at, sum_to(TARGET))

let res = ok(after)
let missing = none()
print("channel:", msg, "atomic:", unwrap(res), "fallback:", unwrap_or(missing, 42))
