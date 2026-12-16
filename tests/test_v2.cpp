#include "frontend/diagnostics.hpp"
#include "frontend/module.hpp"
#include "frontend/sema.hpp"
#include "pkg/pkg_manager.hpp"
#include "platform/platform.hpp"
#include "runtime/dataset.hpp"
#include "runtime/gpu.hpp"
#include "runtime/interpreter.hpp"
#include "runtime/json.hpp"
#include "runtime/net.hpp"
#include "runtime/nn.hpp"
#include "runtime/persist.hpp"
#include "runtime/tensor.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

namespace {

struct RunResult {
    bool ok = false;
    std::string stdout_text;
    std::string diags_text;
};

// Embed a filesystem path in generated REX source as a raw string literal so
// Windows backslashes are not mistaken for escape sequences.
std::string rex_path_literal(const std::string& path) {
    if (path.find("\"") == std::string::npos) return "r\"" + path + "\"";
    if (path.find('\'') == std::string::npos) return "r'" + path + "'";
    std::string escaped;
    for (char c : path) {
        if (c == '\\' || c == '"') escaped.push_back('\\');
        escaped.push_back(c);
    }
    return "\"" + escaped + "\"";
}

RunResult run_rex_src(const std::string& src) {
    RunResult r;
    fs::path tmp = fs::temp_directory_path() / "rex_v2_src_test.rex";
    {
        std::ofstream f(tmp);
        f << src;
    }
    rex::DiagnosticEngine diags;
    rex::ModuleLoader loader(diags);
    rex::ModuleGraph graph = loader.load_file(tmp.string());
    if (!diags.has_errors()) {
        rex::SemanticAnalyzer sema(diags);
        sema.analyze_graph(graph);
    }
    r.diags_text = diags.format_all();
    if (diags.has_errors()) {
        fs::remove(tmp);
        return r;
    }
    std::ostringstream oss;
    try {
        rex::Interpreter interp(oss);
        interp.execute_graph(graph);
        r.ok = true;
    } catch (const std::exception& ex) {
        r.diags_text += ex.what();
    }
    r.stdout_text = oss.str();
    fs::remove(tmp);
    return r;
}

} // namespace

void run_v2_tests(int& tests_passed, int& tests_failed) {
    auto check = [&](bool cond, const std::string& name) {
        if (cond) {
            ++tests_passed;
        } else {
            ++tests_failed;
            std::cerr << "[FAIL] " << name << "\n";
        }
    };

    // 1. Phase 1: Physical compact tensor memory & zero-copy views
    {
        auto t_f64 = rex::Tensor::zeros({100, 100}, rex::DType::F64, false);
        auto t_f32 = rex::Tensor::zeros({100, 100}, rex::DType::F32, false);
        auto t_i32 = rex::Tensor::zeros({100, 100}, rex::DType::I32, false);
        check(t_f64->storage_bytes() == 80000, "v2.0.0: f64 [100,100] uses 80000 bytes");
        check(t_f32->storage_bytes() == 40000, "v2.0.0: f32 [100,100] physically uses 40000 bytes (50% of f64)");
        check(t_i32->storage_bytes() == 40000, "v2.0.0: i32 [100,100] physically uses 40000 bytes (50% of i64)");

        // Zero-copy slice and transpose
        size_t live_before = rex::rex_live_tensor_bytes();
        auto sl = rex::tensor_slice(t_f32, 0, 10, 50);
        auto tr = rex::tensor_transpose(t_f32);
        size_t live_after = rex::rex_live_tensor_bytes();
        check(sl->storage.get() == t_f32->storage.get() &&
              tr->storage.get() == t_f32->storage.get() &&
              live_after == live_before,
              "v2.0.0: slice and transpose are zero-copy views");

        // Gradient dtype policy: f32 tensor gets f32 grad (4 bytes/elem), integer rejects requires_grad
        auto p32 = rex::Tensor::ones({10, 10}, rex::DType::F32, true);
        check(p32->grad_bytes() == 400, "v2.0.0: f32 parameter gradient buffer uses compact f32 (400 bytes)");
        bool int_grad_rejected = false;
        try {
            rex::Tensor::zeros({4}, rex::DType::I32, true);
        } catch (const std::exception&) {
            int_grad_rejected = true;
        }
        check(int_grad_rejected, "v2.0.0: integer tensor rejects requires_grad");

        // Overflow-safe shape calculation
        bool overflow_caught = false;
        try {
            rex::safe_shape_numel({1LL << 40, 1LL << 40});
        } catch (const std::exception&) {
            overflow_caught = true;
        }
        check(overflow_caught, "v2.0.0: tensor shape multiplication overflow rejected");
    }

    // 2. Phase 2: GPU discovery & honest unavailable backend diagnostics
    {
        auto devs = rex::GpuRuntime::instance().discover_devices();
        bool has_cpu = false;
        for (const auto& d : devs) {
            if (d.backend == rex::BackendKind::CPU && d.available) has_cpu = true;
        }
        check(has_cpu, "v2.0.0: GPU runtime discovers CPU host device");

        auto r_gpu = run_rex_src(
            "let t = tensor_from([1.0, 2.0], \"f32\")\n"
            "print(tensor_device(t))\n"
            "let t_cpu = tensor_to_device(t, \"cpu\")\n"
            "print(tensor_device(t_cpu))\n"
            "if !gpu_is_available(\"cuda\") {\n"
            "  try {\n"
            "    let tg = tensor_to_device(t, \"cuda\")\n"
            "    print(tg)\n"
            "  } catch e {\n"
            "    print(\"cuda_honestly_rejected\")\n"
            "  }\n"
            "} else {\n"
            "  print(\"cuda_honestly_rejected\")\n"
            "}\n"
        );
        check(r_gpu.ok && r_gpu.stdout_text == "cpu\ncpu\ncuda_honestly_rejected\n",
              "v2.0.0: explicit device placement and honest GPU unavailability error");
    }

    // 3. Phase 3: Conv2D, Pool2D, BatchNorm, Dropout, Embedding, Attention, GELU, BCE, AdamW, LR schedulers
    {
        // Conv2D finite-difference gradient check
        auto x = rex::Tensor::rand_normal({1, 1, 4, 4}, 0.0, 1.0, rex::DType::F64, true);
        auto w = rex::Tensor::rand_normal({1, 1, 2, 2}, 0.0, 0.5, rex::DType::F64, true);
        auto b = rex::Tensor::zeros({1}, rex::DType::F64, true);
        auto conv_loss_fn = [&]() {
            auto y = rex::tensor_gelu(rex::tensor_conv2d(x, w, b, 1, 0));
            return rex::tensor_sum(y)->get_flat(0);
        };
        auto y = rex::tensor_gelu(rex::tensor_conv2d(x, w, b, 1, 0));
        auto loss = rex::tensor_sum(y);
        rex::tensor_backward(loss);

        bool conv_grad_ok = true;
        const double eps = 1e-6;
        for (size_t i = 0; i < w->numel(); ++i) {
            double orig = w->get_flat(i);
            w->set_flat(i, orig + eps);
            double lp = conv_loss_fn();
            w->set_flat(i, orig - eps);
            double lm = conv_loss_fn();
            w->set_flat(i, orig);
            double ng = (lp - lm) / (2.0 * eps);
            if (std::abs(ng - w->grad_get_flat(i)) > 1e-4) conv_grad_ok = false;
        }
        check(conv_grad_ok, "v2.0.0: Conv2D + GELU analytical gradients match finite differences");

        auto r_ml = run_rex_src(
            "seed_rng(7)\n"
            "let x = tensor_ones([2, 3, 4, 4])\n"
            "let c = conv2d(x, tensor_kaiming([2, 3, 3, 3]), tensor_zeros([2]), 1, 1)\n"
            "let p = max_pool2d(c, 2)\n"
            "print(shape(c), shape(p))\n"
            "let q = tensor_rand([3, 4])\n"
            "let att = attention(q, q, q)\n"
            "print(shape(att))\n"
            "let emb = embedding(tensor_rand([10, 4]), tensor_from([1, 3, 5], \"i64\"))\n"
            "print(shape(emb))\n"
            "let m = nn_sequential([layer_linear(2, 4), layer_gelu(), layer_dropout(0.5), layer_linear(4, 1), layer_sigmoid()])\n"
            "model_eval(m)\n"
            "let p1 = forward(m, tensor_ones([2, 2]))\n"
            "let p2 = forward(m, tensor_ones([2, 2]))\n"
            "print(t_get(sum((p1 - p2) * (p1 - p2)), []) < 1e-12)\n"
            "let opt = adamw(parameters(m), 0.01, 0.01)\n"
            "let lr1 = lr_cosine(opt, 5, 10, 0.001)\n"
            "print(lr1 < 0.01 && lr1 > 0.001)\n"
        );
        check(r_ml.ok && r_ml.stdout_text == "[2, 2, 4, 4] [2, 2, 2, 2]\n[3, 4]\n[3, 4]\ntrue\ntrue\n",
              "v2.0.0: Conv2D, MaxPool2D, Attention, Embedding, GELU, Dropout eval, AdamW, Cosine LR");
    }

    // 4. Phase 4: Streaming large CSV dataset within bounded memory budget
    {
        fs::path tmp_csv = fs::temp_directory_path() / "rex_v2_stream_20k.csv";
        {
            std::ofstream f(tmp_csv);
            f << "x1,x2,y\n";
            for (int i = 0; i < 20000; ++i) {
                f << (i % 10) * 0.1 << "," << (i % 5) * 0.2 << "," << (i % 2) << "\n";
            }
        }
        rex::rex_reset_peak_tensor_bytes();
        size_t base_bytes = rex::rex_live_tensor_bytes();
        auto st = rex::DatasetStream::from_csv(tmp_csv.string(), 500, true, -1, 65536);
        size_t batches = 0;
        size_t total_rows = 0;
        while (st->has_next()) {
            auto [bx, by] = st->next_batch();
            total_rows += static_cast<size_t>(bx->shape[0]);
            ++batches;
        }
        st->close();
        size_t peak_delta = rex::rex_peak_tensor_bytes() - base_bytes;
        fs::remove(tmp_csv);

        // 20,000 rows * 3 cols * 8B = 480,000 bytes if eager; streaming 500-row batches stays <= 65,536 bytes!
        check(batches == 40 && total_rows == 20000 && peak_delta <= 65536,
              "v2.0.0: 20,000-row CSV streamed in 40 batches with peak tensor memory <= 64 KiB");
    }

    // 5. Phase 5, 6, 7: Real local HTTP + HTTPS servers, JSON, Downloads, SHA-256, API Retry & Secret Redaction
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v2_net_test";
        fs::remove_all(tmp);
        fs::create_directories(tmp);

        // Generate self-signed cert for 127.0.0.1 in /tmp/
        std::string cert_file = (tmp / "cert.pem").string();
        std::string key_file = (tmp / "key.pem").string();
        std::string port_file = (tmp / "ports.txt").string();
        std::string dl_payload = "REX_MODEL_BINARY_PAYLOAD_V2";
        std::string expected_sha = rex::sha256_string(dl_payload);

        // v4.0.0 shelled out to `openssl`, `python3 ... &` and `sleep`, none of
        // which exist as written on Windows. We now spawn them argv-style via the
        // platform layer and try the usual interpreter names.
        auto ssl_proc = rex::platform::run_process(
            {"openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
             "-keyout", key_file, "-out", cert_file, "-days", "1",
             "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"});
        int rc_ssl = (ssl_proc.exited && ssl_proc.exit_code == 0) ? 0 : 1;
        std::string ssl_note = ssl_proc.error;

        std::string srv_script = (tmp / "srv.py").string();
        {
            std::ofstream sf(srv_script);
            sf << R"PY(
import http.server, json, ssl, sys, threading, time

cert_file, key_file, port_file, payload = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
retry_state = {"count": 0}

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path.startswith("/json"):
            body = json.dumps({"ok": True, "path": self.path, "auth": self.headers.get("Authorization", "")}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/download":
            b = payload.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/retry":
            retry_state["count"] += 1
            if retry_state["count"] < 2:
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                b = b'{"recovered":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln)
        self.send_response(201)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

http_srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
https_srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(certfile=cert_file, keyfile=key_file)
https_srv.socket = ctx.wrap_socket(https_srv.socket, server_side=True)

with open(port_file, "w") as pf:
    pf.write(f"{http_srv.server_address[1]}\n{https_srv.server_address[1]}\n")

t1 = threading.Thread(target=http_srv.serve_forever, daemon=True)
t2 = threading.Thread(target=https_srv.serve_forever, daemon=True)
t1.start()
t2.start()
time.sleep(8)
)PY";
        }

        // Declared outside the launch block so it stays alive across the
        // assertions below. A discarded std::future whose task is still running
        // blocks in its destructor, which would serialise the server and the
        // client instead of letting them run concurrently.
        std::future<rex::platform::ProcessResult> server_future;

        if (rc_ssl == 0) {
            // Launch the server in the background so we can drive it from REX.
            // The Python script self-terminates after its serve window.
            std::vector<std::string> server_argv;
            bool python_found = false;
            for (const char* py : {"python3", "python", "py"}) {
                server_argv = {py, srv_script, cert_file, key_file, port_file, dl_payload};
                auto probe = rex::platform::run_process({py, "-c", "import sys; sys.exit(0)"});
                if (probe.started && probe.exited && probe.exit_code == 0) {
                    python_found = true;
                    break;
                }
            }
            if (python_found) {
                server_future = std::async(std::launch::async, [server_argv]() {
                    return rex::platform::run_process(server_argv);
                });
                // Wait for the server to publish its ports (bounded, no shell).
                for (int w = 0; w < 200 && !fs::exists(port_file); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            } else {
                std::cerr << "[info] Python interpreter not found; local HTTP/HTTPS server tests skipped\n";
            }
        } else {
            std::cerr << "[info] openssl unavailable (" << ssl_note
                      << "); local HTTPS server tests skipped\n";
        }

        if (fs::exists(port_file)) {
            std::ifstream pf(port_file);
            int http_port = 0, https_port = 0;
            pf >> http_port >> https_port;

            std::string dl_dest = (tmp / "downloaded.rexm").string();
            auto r_net = run_rex_src(
                "let g = http_get(\"http://127.0.0.1:" + std::to_string(http_port) + "/json?a=1\")\n"
                "let j = json_parse(g.body)\n"
                "print(g.status, j.ok)\n"
                "let p = http_post(\"http://127.0.0.1:" + std::to_string(http_port) + "/echo\", {\"Content-Type\": \"application/json\"}, {\"msg\": \"hi\"})\n"
                "print(p.status, json_parse(p.body).msg)\n"
                "let hs = http_get(\"https://127.0.0.1:" + std::to_string(https_port) + "/json\", {}, null, {\"ca_file\": " + rex_path_literal(cert_file) + "})\n"
                "print(hs.status)\n"
                "let dl = download_file(\"https://127.0.0.1:" + std::to_string(https_port) + "/download\", " + rex_path_literal(dl_dest) + ", {\"sha256\": \"" + expected_sha + "\", \"ca_file\": " + rex_path_literal(cert_file) + "})\n"
                "print(dl.ok, dl.sha256 == \"" + expected_sha + "\")\n"
                "let api = api_request({\"url\": \"http://127.0.0.1:" + std::to_string(http_port) + "/retry\", \"token\": \"secret_tok_123\", \"max_retries\": 3, \"backoff_ms\": 10, \"log\": true})\n"
                "print(api.status, str_contains(api.logs[0], \"secret_tok_123\"), str_contains(api.logs[0], \"***REDACTED***\"))\n"
            );
            const std::string expected_net = "200 true\n201 hi\n200\ntrue true\n200 false true\n";
            if (!(r_net.ok && r_net.stdout_text == expected_net)) {
                // Report exactly what came back: a bare "[FAIL]" hides whether the
                // server was unreachable, TLS failed, or a value differed.
                std::cerr << "  [diag] http=" << http_port << " https=" << https_port
                          << " ok=" << r_net.ok << "\n";
                std::cerr << "  [diag] expected: " << expected_net;
                std::cerr << "  [diag] actual  : " << r_net.stdout_text;
                if (!r_net.diags_text.empty()) std::cerr << "  [diag] diags   : " << r_net.diags_text;
            }
            check(r_net.ok && r_net.stdout_text == expected_net,
                  "v2.0.0: HTTP/HTTPS (TLS verified), JSON, SHA-256 download, API 429 retry & secret redaction");

            // Untrusted HTTPS cert MUST fail by default when ca_file is not provided
            bool tls_rejected = false;
            try {
                rex::HttpRequest req;
                req.url = "https://127.0.0.1:" + std::to_string(https_port) + "/json";
                rex::http_request(req);
            } catch (const std::exception&) {
                tls_rejected = true;
            }
            check(tls_rejected, "v2.0.0: HTTPS rejects untrusted self-signed cert by default");

            // Path traversal rejection
            bool trav_rejected = false;
            try {
                rex::sanitize_destination_path("../outside.bin");
            } catch (const std::exception&) {
                trav_rejected = true;
            }
            check(trav_rejected, "v2.0.0: download_file rejects '../' path traversal");
        }
        fs::remove_all(tmp);
    }

    // 6. Phase 8: REX Package Manager (init, add, install, lockfile, transitive deps, SHA-256)
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v2_pkg_test";
        fs::remove_all(tmp);
        fs::path reg = tmp / "registry";
        fs::path proj = tmp / "app";
        fs::create_directories(reg);

        std::string u_src = (reg / "nn_utils-1.2.0.rex").string();
        std::string v_src = (reg / "vision-0.5.0.rex").string();
        { std::ofstream f(u_src); f << "fn helper() -> i64 { return 42 }\n"; }
        { std::ofstream f(v_src); f << "fn vscore() -> i64 { return 99 }\n"; }
        std::string u_sha = rex::sha256_file(u_src);
        std::string v_sha = rex::sha256_file(v_src);

        {
            std::ofstream f(reg / "index.json");
            f << "{\n"
              << "  \"packages\": {\n"
              << "    \"nn_utils\": [{\"version\": \"1.2.0\", \"sha256\": \"" << u_sha << "\", \"source\": \"nn_utils-1.2.0.rex\", \"description\": \"NN helpers\"}],\n"
              << "    \"vision\": [{\"version\": \"0.5.0\", \"sha256\": \"" << v_sha << "\", \"source\": \"vision-0.5.0.rex\", \"description\": \"Vision ops\", \"dependencies\": {\"nn_utils\": \"^1.0.0\"}}]\n"
              << "  }\n"
              << "}\n";
        }

        rex::PackageManager pm(proj.string(), reg.string());
        check(pm.cmd_init("app") == 0, "v2.0.0: rex init creates rex.toml");
        check(pm.cmd_add("vision") == 0, "v2.0.0: rex add resolves transitive deps & verifies SHA-256");
        check(fs::exists(proj / "rex.lock") &&
              fs::exists(proj / ".rex_pkgs" / "vision" / "lib.rex") &&
              fs::exists(proj / ".rex_pkgs" / "nn_utils" / "lib.rex"),
              "v2.0.0: rex.lock and transitive packages installed locally");
        fs::remove_all(tmp);
    }

    // 7. Phase 11: REXM v2 persistence, checkpoints & ONNX-JSON export
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v2_persist_test";
        fs::remove_all(tmp);
        fs::create_directories(tmp);
        std::string mpath = (tmp / "net.rexm").string();
        std::string opath = (tmp / "net.onnx.json").string();

        auto r_p = run_rex_src(
            "let m = nn_sequential([layer_linear(2, 4), layer_gelu(), layer_batch_norm(4), layer_linear(4, 1)])\n"
            "let opt = adamw(parameters(m), 0.01, 0.01)\n"
            "save_checkpoint(m, opt, 12, " + rex_path_literal(mpath) + ")\n"
            "let ep = load_checkpoint(m, opt, " + rex_path_literal(mpath) + ")\n"
            "export_onnx_json(m, " + rex_path_literal(opath) + ")\n"
            "print(ep)\n"
        );
        check(r_p.ok && r_p.stdout_text == "12\n" && fs::exists(opath),
              "v2.0.0: REXM v2 checkpoint save/load and ONNX-JSON export");
        fs::remove_all(tmp);
    }
}
