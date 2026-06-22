// 该 demo 测试 pure MLWE-domain 链式 PT-CT 矩阵乘法。
// 输入直接用 demo 级 MLWE 方式加密，中间和最终都保持 MLWE，不执行 RLWE 转换和 ModPack。

#include "demo_common.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(CKKS_MATRIX_USE_OPENBLAS)
#include <cblas.h>
#endif

int main() {
    try {
#if defined(_OPENMP)
        std::cout << "OpenMP max threads=" << omp_get_max_threads();
#else
        std::cout << "OpenMP unavailable";
#endif
#if defined(CKKS_MATRIX_USE_OPENBLAS)
        const char* threads = std::getenv("OPENBLAS_NUM_THREADS");
        if (threads != nullptr && threads[0] != '\0') {
            const int requested = std::atoi(threads);
            if (requested > 0)
                openblas_set_num_threads(requested);
        }
        std::cout << ", OpenBLAS threads=" << openblas_get_num_threads();
#endif
        std::cout << std::endl;

        const ckks_matrix::DemoParameters parameters{
            16384,
            38,
            {60, 40, 60, 40, 60, 60},
            0.1,
        };
        const std::vector<ckks_matrix::ChainStep> steps = {
            {"U0", "M0", "M1", {128, 1024, 128}},
            {"U1", "M1", "M2", {128, 128, 128}},
            {"U2", "M2", "M3", {256, 128, 128}},
            {"U3", "M3", "M4", {4096, 256, 128}},
        };
        ckks_matrix::run_pt_ct_chain_pure_mlwe("demo_4_MLWE", parameters, 128, 1024, steps, true);
        std::cout << "demo_4_MLWE passed." << std::endl;
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
