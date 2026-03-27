#include "mlp.h"
#include <vector>
#include <iostream>
#include <chrono>
#include <random>

using namespace std;
using namespace std::chrono;

int main(int argc, char** argv) {
    size_t in_dim = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t hidden_dim = (argc > 2) ? atoi(argv[2]) : 4096;
    size_t out_dim = (argc > 3) ? atoi(argv[3]) : 1000;
    size_t batch = (argc > 4) ? atoi(argv[4]) : 16;
    int repeats = (argc > 5) ? atoi(argv[5]) : 20;

    cout << "Config: in=" << in_dim << " hidden=" << hidden_dim
         << " out=" << out_dim << " batch=" << batch << " repeats=" << repeats << "\n";

    MLP net({in_dim, hidden_dim, out_dim});
    net.init_random(42);

    vector<float> input(batch * in_dim);
    mt19937 rng(123);
    uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto &x : input) x = d(rng);

    vector<float> output;
    net.forward(input, batch, output); // warmup

    // ---- CPU benchmark ----
    auto c0 = high_resolution_clock::now();
    for (int i = 0; i < repeats; ++i) {
        net.forward_cpu(input, batch, output);
    }
    auto c1 = high_resolution_clock::now();

    double cpu_ms = duration<double, std::milli>(c1 - c0).count();
    cout << "CPU avg inference time: "
        << (cpu_ms / repeats) << " ms\n";

    // ---- GPU benchmark ----
    net.forward(input, batch, output); // warmup

    auto g0 = high_resolution_clock::now();
    for (int i = 0; i < repeats; ++i) {
        net.forward(input, batch, output);
    }
    auto g1 = high_resolution_clock::now();

    double gpu_ms = duration<double, std::milli>(g1 - g0).count();
    cout << "GPU avg inference time: "
        << (gpu_ms / repeats) << " ms\n";

    // ---- Speedup ----
    cout << "Speedup: "
        << (cpu_ms / gpu_ms) << "x\n";
    
    


    return 0;
}
