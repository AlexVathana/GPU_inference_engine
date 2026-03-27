#include <iostream>
#include <cuda_runtime.h>
#include <cublas_v2.h>
using namespace std;

void cuda_gemm(const float* hA, const float* hB, float *hC, 
				size_t N, size_t K, size_t M)
{

	float *dA = nullptr, *dB = nullptr, *dC = nullptr;
	size_t sizeA = N * K * sizeof(float);
	size_t sizeB = K * M * sizeof(float);
	size_t sizeC = N * M * sizeof(float);
+
	cudaMalloc(&dA, sizeA);
	cudaMalloc(&dB, sizeB);
	cudaMalloc(&dC, sizeC);

	cudaMemcpy(dA, hA, sizeA, cudaMemcpyHostToDevice);
	cudaMemcpy(dB, hB, sizeB, cudaMemcpyHostToDevice);

	cublasHandle_t handle;
	cublasCreate(&handle);

	const float alpha = 1.0f, beta = 0.0f;

	cublasSgemm(handle,
				CUBLAS_OP_N, CUBLAS_OP_N,
				M, N, K,
				&alpha,
				dB, M,
				dA, K,
				&beta,
				dC, M
	);

	cudaMemcpy(hC, dC, sizeC, cudaMemcpyDeviceToHost);

	cublasDestroy(handle);
	cudaFree(dA);
	cudaFree(dB);
	cudaFree(dC);

}




