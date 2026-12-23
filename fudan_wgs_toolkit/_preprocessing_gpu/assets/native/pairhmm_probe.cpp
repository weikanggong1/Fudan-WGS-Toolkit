// Verify the linked provider and optionally open the assigned CUDA device.
// No reads or haplotypes are needed. Computation is audited during the sample run.
#include "pairhmm_cuda.h"
#include <iostream>
#include <memory>
#include <string>

int main(int argc, char **argv) {
    const bool check_device = argc == 3 && std::string(argv[2]) == "--gpu";
    if (argc != 2 && !check_device) return 2;
    const char *provider = phmm_cuda_provider();
    if (!provider || std::string(provider) != argv[1]) {
        std::cerr << "Unexpected PairHMM provider\n";
        return 1;
    }
    if (check_device) {
        char error[1024]{};
        phmm_cuda_context *context = nullptr;
        if (phmm_cuda_create(0, 32u << 20, 1, &context, error, sizeof(error)) || !context) {
            std::cerr << "Cannot open PairHMM CUDA context: " << error << '\n';
            return 1;
        }
        std::unique_ptr<phmm_cuda_context, decltype(&phmm_cuda_destroy)>
            guard(context, phmm_cuda_destroy);
        phmm_stats stats{};
        if (phmm_cuda_get_stats(context, &stats) || stats.device_ordinal != 0 ||
                stats.compute_calls || stats.input_pairs || stats.gpu_kernel_launches) {
            std::cerr << "Invalid initial PairHMM device state\n";
            return 1;
        }
    }
    std::cout << "{\"provider_checked\":true,\"device_checked\":"
              << (check_device ? "true" : "false") << "}\n";
}
