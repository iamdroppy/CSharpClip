using System;

namespace ClipSharp
{
    /// <summary>
    /// Interface for compute backends.
    /// </summary>
    public interface IComputeBackend
    {
        /// <summary>
        /// 2D matrix multiplication: A (aRows x aCols) @ B (bRows x bCols) -> C (aRows x bCols).
        /// </summary>
        float[] MatMul2D(float[] a, int aRows, int aCols, float[] b, int bRows, int bCols);

        /// <summary>
        /// 2D convolution operation.
        /// </summary>
        float[] Conv2D(float[] input, int batch, int inC, int inH, int inW,
                       float[] kernel, int outC, int kH, int kW,
                       int strideH, int strideW, int padH, int padW);

        /// <summary>
        /// 2D average pooling operation.
        /// </summary>
        float[] AvgPool2D(float[] input, int batch, int channels, int inH, int inW,
                          int kernelH, int kernelW, int strideH, int strideW, int padH, int padW);
    }

    /// <summary>
    /// CPU backend implementing compute operations using standard C# loops with cache-friendly tiling.
    /// Singleton pattern for efficient resource usage.
    /// </summary>
    public class CpuBackend : IComputeBackend
    {
        /// <summary>
        /// Singleton instance of CpuBackend.
        /// </summary>
        public static CpuBackend Instance { get; } = new CpuBackend();

        private const int TILE_SIZE = 32;

        /// <summary>
        /// 2D matrix multiplication using tiled triple-loop algorithm for cache efficiency.
        /// </summary>
        /// <param name="a">Input matrix A (row-major)</param>
        /// <param name="aRows">Number of rows in A</param>
        /// <param name="aCols">Number of columns in A (= bRows)</param>
        /// <param name="b">Input matrix B (row-major)</param>
        /// <param name="bRows">Number of rows in B (= aCols)</param>
        /// <param name="bCols">Number of columns in B</param>
        /// <returns>Output matrix C (row-major)</returns>
        public float[] MatMul2D(float[] a, int aRows, int aCols, float[] b, int bRows, int bCols)
        {
            if (aCols != bRows)
                throw new ArgumentException("Matrix dimensions incompatible for multiplication");

            float[] c = new float[aRows * bCols];

            // Use unsafe pointers for better performance
            unsafe
            {
                fixed (float* pA = a, pB = b, pC = c)
                {
                    // Tiled matrix multiplication for cache locality
                    for (int ii = 0; ii < aRows; ii += TILE_SIZE)
                    {
                        for (int jj = 0; jj < bCols; jj += TILE_SIZE)
                        {
                            for (int kk = 0; kk < aCols; kk += TILE_SIZE)
                            {
                                // Process tile
                                int iEnd = Math.Min(ii + TILE_SIZE, aRows);
                                int jEnd = Math.Min(jj + TILE_SIZE, bCols);
                                int kEnd = Math.Min(kk + TILE_SIZE, aCols);

                                for (int i = ii; i < iEnd; i++)
                                {
                                    for (int j = jj; j < jEnd; j++)
                                    {
                                        float sum = pC[i * bCols + j];
                                        for (int k = kk; k < kEnd; k++)
                                        {
                                            sum += pA[i * aCols + k] * pB[k * bCols + j];
                                        }
                                        pC[i * bCols + j] = sum;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            return c;
        }

        /// <summary>
        /// 2D convolution using direct convolution (not im2col for clarity).
        /// </summary>
        /// <param name="input">Input tensor (batch x inC x inH x inW) in row-major</param>
        /// <param name="batch">Batch size</param>
        /// <param name="inC">Input channels</param>
        /// <param name="inH">Input height</param>
        /// <param name="inW">Input width</param>
        /// <param name="kernel">Kernel weights (outC x inC x kH x kW) in row-major</param>
        /// <param name="outC">Output channels</param>
        /// <param name="kH">Kernel height</param>
        /// <param name="kW">Kernel width</param>
        /// <param name="strideH">Vertical stride</param>
        /// <param name="strideW">Horizontal stride</param>
        /// <param name="padH">Vertical padding</param>
        /// <param name="padW">Horizontal padding</param>
        /// <returns>Output tensor (batch x outC x outH x outW) in row-major</returns>
        public float[] Conv2D(float[] input, int batch, int inC, int inH, int inW,
                              float[] kernel, int outC, int kH, int kW,
                              int strideH, int strideW, int padH, int padW)
        {
            int outH = (inH + 2 * padH - kH) / strideH + 1;
            int outW = (inW + 2 * padW - kW) / strideW + 1;
            float[] output = new float[batch * outC * outH * outW];

            for (int b = 0; b < batch; b++)
            {
                for (int oc = 0; oc < outC; oc++)
                {
                    for (int oh = 0; oh < outH; oh++)
                    {
                        for (int ow = 0; ow < outW; ow++)
                        {
                            float sum = 0f;

                            for (int ic = 0; ic < inC; ic++)
                            {
                                for (int khy = 0; khy < kH; khy++)
                                {
                                    for (int kwx = 0; kwx < kW; kwx++)
                                    {
                                        int ih = oh * strideH + khy - padH;
                                        int iw = ow * strideW + kwx - padW;

                                        if (ih >= 0 && ih < inH && iw >= 0 && iw < inW)
                                        {
                                            int inputIdx = b * (inC * inH * inW) +
                                                          ic * (inH * inW) +
                                                          ih * inW +
                                                          iw;

                                            int kernelIdx = oc * (inC * kH * kW) +
                                                           ic * (kH * kW) +
                                                           khy * kW +
                                                           kwx;

                                            sum += input[inputIdx] * kernel[kernelIdx];
                                        }
                                    }
                                }
                            }

                            int outputIdx = b * (outC * outH * outW) +
                                           oc * (outH * outW) +
                                           oh * outW +
                                           ow;
                            output[outputIdx] = sum;
                        }
                    }
                }
            }

            return output;
        }

        /// <summary>
        /// 2D average pooling operation.
        /// </summary>
        /// <param name="input">Input tensor (batch x channels x inH x inW) in row-major</param>
        /// <param name="batch">Batch size</param>
        /// <param name="channels">Number of channels</param>
        /// <param name="inH">Input height</param>
        /// <param name="inW">Input width</param>
        /// <param name="kernelH">Pooling kernel height</param>
        /// <param name="kernelW">Pooling kernel width</param>
        /// <param name="strideH">Vertical stride</param>
        /// <param name="strideW">Horizontal stride</param>
        /// <param name="padH">Vertical padding</param>
        /// <param name="padW">Horizontal padding</param>
        /// <returns>Output tensor (batch x channels x outH x outW) in row-major</returns>
        public float[] AvgPool2D(float[] input, int batch, int channels, int inH, int inW,
                                 int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
        {
            int outH = (inH + 2 * padH - kernelH) / strideH + 1;
            int outW = (inW + 2 * padW - kernelW) / strideW + 1;
            float[] output = new float[batch * channels * outH * outW];

            for (int b = 0; b < batch; b++)
            {
                for (int c = 0; c < channels; c++)
                {
                    for (int oh = 0; oh < outH; oh++)
                    {
                        for (int ow = 0; ow < outW; ow++)
                        {
                            float sum = 0f;
                            int count = 0;

                            for (int khy = 0; khy < kernelH; khy++)
                            {
                                for (int kwx = 0; kwx < kernelW; kwx++)
                                {
                                    int ih = oh * strideH + khy - padH;
                                    int iw = ow * strideW + kwx - padW;

                                    if (ih >= 0 && ih < inH && iw >= 0 && iw < inW)
                                    {
                                        int inputIdx = b * (channels * inH * inW) +
                                                      c * (inH * inW) +
                                                      ih * inW +
                                                      iw;

                                        sum += input[inputIdx];
                                        count++;
                                    }
                                }
                            }

                            int outputIdx = b * (channels * outH * outW) +
                                           c * (outH * outW) +
                                           oh * outW +
                                           ow;

                            output[outputIdx] = sum / count;
                        }
                    }
                }
            }

            return output;
        }
    }
}
