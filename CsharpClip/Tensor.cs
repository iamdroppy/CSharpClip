using System;
using System.Collections.Generic;
using System.Linq;

namespace ClipSharp
{
    /// <summary>
    /// Core tensor class for CLIP neural network. All data is contiguous float[] in row-major (C) order.
    /// Replaces PyTorch tensors with a pure C# implementation.
    /// </summary>
    public class Tensor
    {
        /// <summary>
        /// Backing array containing all tensor data in row-major order.
        /// </summary>
        public float[] Data { get; private set; }

        /// <summary>
        /// Shape of the tensor (e.g., [2, 3, 4] for 3D tensor).
        /// </summary>
        public int[] Shape { get; private set; }

        /// <summary>
        /// Strides for row-major layout (computed from shape).
        /// </summary>
        private int[] _strides;

        /// <summary>
        /// Number of dimensions.
        /// </summary>
        public int Ndim => Shape.Length;

        /// <summary>
        /// Total number of elements.
        /// </summary>
        public int Length => Data.Length;

        /// <summary>
        /// Static compute backend for expensive operations.
        /// </summary>
        public static IComputeBackend Backend { get; set; } = CpuBackend.Instance;

        // Internal constructor (accessible within assembly for WeightLoader, ImagePreprocessor)
        internal Tensor(float[] data, int[] shape)
        {
            Data = data;
            Shape = (int[])shape.Clone();
            _strides = ComputeStrides(Shape);
        }

        #region Factory Methods

        /// <summary>
        /// Create a tensor filled with zeros.
        /// </summary>
        public static Tensor Zeros(params int[] shape)
        {
            int count = Product(shape);
            return new Tensor(new float[count], shape);
        }

        /// <summary>
        /// Create a tensor filled with ones.
        /// </summary>
        public static Tensor Ones(params int[] shape)
        {
            float[] data = new float[Product(shape)];
            for (int i = 0; i < data.Length; i++)
                data[i] = 1f;
            return new Tensor(data, shape);
        }

        /// <summary>
        /// Create an uninitialized tensor.
        /// </summary>
        public static Tensor Empty(params int[] shape)
        {
            return new Tensor(new float[Product(shape)], shape);
        }

        /// <summary>
        /// Wrap an existing float array with the given shape.
        /// </summary>
        public static Tensor FromArray(float[] data, params int[] shape)
        {
            if (Product(shape) != data.Length)
                throw new ArgumentException("Shape size does not match array length");
            return new Tensor(data, shape);
        }

        /// <summary>
        /// Convert a 2D array to a tensor.
        /// </summary>
        public static Tensor FromArray2D(float[,] data)
        {
            int rows = data.GetLength(0);
            int cols = data.GetLength(1);
            float[] flat = new float[rows * cols];
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    flat[i * cols + j] = data[i, j];
            return new Tensor(flat, new int[] { rows, cols });
        }

        /// <summary>
        /// Convert a 1D array to a tensor.
        /// </summary>
        public static Tensor FromArray1D(float[] data)
        {
            return new Tensor((float[])data.Clone(), new int[] { data.Length });
        }

        /// <summary>
        /// Create a tensor with values [0, 1, 2, ..., n-1].
        /// </summary>
        public static Tensor Arange(int n)
        {
            float[] data = new float[n];
            for (int i = 0; i < n; i++)
                data[i] = i;
            return new Tensor(data, new int[] { n });
        }

        /// <summary>
        /// Create a tensor filled with a specific value.
        /// </summary>
        public static Tensor Full(float value, params int[] shape)
        {
            float[] data = new float[Product(shape)];
            for (int i = 0; i < data.Length; i++)
                data[i] = value;
            return new Tensor(data, shape);
        }

        /// <summary>
        /// Concatenate tensors along a dimension.
        /// </summary>
        public static Tensor Cat(Tensor[] tensors, int dim)
        {
            if (tensors.Length == 0)
                throw new ArgumentException("Need at least one tensor to concatenate");

            // Verify all shapes match except at dim
            int ndim = tensors[0].Ndim;
            for (int i = 1; i < tensors.Length; i++)
            {
                if (tensors[i].Ndim != ndim)
                    throw new ArgumentException("All tensors must have same number of dimensions");
                for (int d = 0; d < ndim; d++)
                {
                    if (d != dim && tensors[i].Shape[d] != tensors[0].Shape[d])
                        throw new ArgumentException("All dimensions except cat dim must match");
                }
            }

            // Compute output shape
            int[] outShape = (int[])tensors[0].Shape.Clone();
            int totalSize = 0;
            for (int i = 0; i < tensors.Length; i++)
                totalSize += tensors[i].Shape[dim];
            outShape[dim] = totalSize;

            // Copy data
            float[] outData = new float[Product(outShape)];
            int offset = 0;
            int strideAtDim = Product(outShape.Skip(dim + 1).ToArray());
            int dimSize = outShape[dim];

            foreach (var t in tensors)
            {
                int srcIdx = 0;
                int srcDimSize = t.Shape[dim];
                int srcStride = Product(t.Shape.Skip(dim + 1).ToArray());

                for (int i = 0; i < t.Length; i++)
                {
                    int dimIdx = (srcIdx / srcStride) % srcDimSize;
                    int dstDimIdx = offset + dimIdx;
                    int blockIdx = srcIdx / (srcStride * srcDimSize);
                    int withinBlock = srcIdx % srcStride;
                    int dstIdx = blockIdx * strideAtDim * dimSize + dstDimIdx * srcStride + withinBlock;
                    outData[dstIdx] = t.Data[i];
                    srcIdx++;
                }
                offset += srcDimSize;
            }

            return new Tensor(outData, outShape);
        }

        /// <summary>
        /// Stack tensors along a new dimension.
        /// </summary>
        public static Tensor Stack(Tensor[] tensors, int dim)
        {
            if (tensors.Length == 0)
                throw new ArgumentException("Need at least one tensor");

            int ndim = tensors[0].Ndim;
            int[] newShape = new int[ndim + 1];
            for (int i = 0; i < dim; i++)
                newShape[i] = tensors[0].Shape[i];
            newShape[dim] = tensors.Length;
            for (int i = dim; i < ndim; i++)
                newShape[i + 1] = tensors[0].Shape[i];

            float[] outData = new float[Product(newShape)];
            int elemSize = Product(tensors[0].Shape);
            int dstStride = elemSize;

            for (int i = 0; i < tensors.Length; i++)
                Array.Copy(tensors[i].Data, 0, outData, i * dstStride, elemSize);

            return new Tensor(outData, newShape);
        }

        #endregion

        #region Shape Operations

        /// <summary>
        /// Reshape tensor. Supports one -1 dimension (inferred).
        /// </summary>
        public Tensor Reshape(params int[] newShape)
        {
            int[] actualShape = (int[])newShape.Clone();
            int inferIdx = -1;
            int knownProd = 1;
            for (int i = 0; i < actualShape.Length; i++)
            {
                if (actualShape[i] == -1)
                {
                    if (inferIdx >= 0)
                        throw new ArgumentException("Only one dimension can be -1");
                    inferIdx = i;
                }
                else
                {
                    knownProd *= actualShape[i];
                }
            }

            if (inferIdx >= 0)
            {
                if (this.Length % knownProd != 0)
                    throw new ArgumentException("Cannot infer dimension");
                actualShape[inferIdx] = this.Length / knownProd;
            }

            if (Product(actualShape) != this.Length)
                throw new ArgumentException("Total size must match");

            return new Tensor((float[])Data.Clone(), actualShape);
        }

        /// <summary>
        /// Permute (reorder) dimensions.
        /// </summary>
        public Tensor Permute(params int[] dims)
        {
            if (dims.Length != Ndim)
                throw new ArgumentException("Permutation must have same length as ndim");

            // Compute new shape
            int[] newShape = new int[Ndim];
            for (int i = 0; i < Ndim; i++)
                newShape[i] = Shape[dims[i]];

            // Compute strides for new shape
            int[] newStrides = ComputeStrides(newShape);

            // Rearrange data: for each position in new tensor, find source position
            float[] newData = new float[Length];
            int[] srcIndices = new int[Ndim];

            for (int flatIdx = 0; flatIdx < Length; flatIdx++)
            {
                // Convert flat index to multi-dim in new layout
                int[] dstIndices = UnflatIndex(flatIdx, newShape);

                // Map to source indices using inverse permutation
                for (int i = 0; i < Ndim; i++)
                    srcIndices[dims[i]] = dstIndices[i];

                // Get source data
                int srcFlatIdx = FlatIndex(srcIndices, _strides);
                newData[flatIdx] = Data[srcFlatIdx];
            }

            return new Tensor(newData, newShape);
        }

        /// <summary>
        /// Transpose two dimensions.
        /// </summary>
        public Tensor Transpose(int dim0, int dim1)
        {
            int[] perm = Enumerable.Range(0, Ndim).ToArray();
            int temp = perm[dim0];
            perm[dim0] = perm[dim1];
            perm[dim1] = temp;
            return Permute(perm);
        }

        /// <summary>
        /// Flatten a range of dimensions.
        /// </summary>
        public Tensor Flatten(int startDim = 0, int endDim = -1)
        {
            if (endDim < 0)
                endDim = Ndim - 1;

            int flatSize = 1;
            for (int i = startDim; i <= endDim; i++)
                flatSize *= Shape[i];

            int[] newShape = new int[Ndim - (endDim - startDim)];
            int idx = 0;
            for (int i = 0; i < startDim; i++)
                newShape[idx++] = Shape[i];
            newShape[idx++] = flatSize;
            for (int i = endDim + 1; i < Ndim; i++)
                newShape[idx++] = Shape[i];

            return Reshape(newShape);
        }

        /// <summary>
        /// Add a dimension of size 1.
        /// </summary>
        public Tensor Unsqueeze(int dim)
        {
            int[] newShape = new int[Ndim + 1];
            for (int i = 0; i < dim; i++)
                newShape[i] = Shape[i];
            newShape[dim] = 1;
            for (int i = dim; i < Ndim; i++)
                newShape[i + 1] = Shape[i];

            return new Tensor((float[])Data.Clone(), newShape);
        }

        /// <summary>
        /// Remove a dimension of size 1. If dim is -1, remove all size-1 dimensions.
        /// </summary>
        public Tensor Squeeze(int dim = -1)
        {
            if (dim < 0)
            {
                // Remove all size-1 dimensions
                var newShapex = Shape.Where(s => s != 1).ToArray();
                return new Tensor((float[])Data.Clone(), newShapex);
            }

            if (Shape[dim] != 1)
                throw new ArgumentException("Dimension to squeeze must have size 1");

            int[] newShape = new int[Ndim - 1];
            int idx = 0;
            for (int i = 0; i < Ndim; i++)
            {
                if (i != dim)
                    newShape[idx++] = Shape[i];
            }

            return new Tensor((float[])Data.Clone(), newShape);
        }

        /// <summary>
        /// Slice tensor along a dimension.
        /// </summary>
        public Tensor Slice(int dim, int start, int end)
        {
            if (start < 0 || end > Shape[dim] || start >= end)
                throw new ArgumentException("Invalid slice range");

            int[] newShape = (int[])Shape.Clone();
            newShape[dim] = end - start;
            float[] newData = new float[Product(newShape)];

            int elemSize = Product(Shape.Skip(dim + 1).ToArray());
            int dimStride = elemSize * Shape[dim];

            int dstIdx = 0;
            for (int i = 0; i < Product(Shape.Take(dim).ToArray()); i++)
            {
                for (int j = start; j < end; j++)
                {
                    int srcStart = i * dimStride + j * elemSize;
                    Array.Copy(Data, srcStart, newData, dstIdx, elemSize);
                    dstIdx += elemSize;
                }
            }

            return new Tensor(newData, newShape);
        }

        /// <summary>
        /// Extract a single row/element along a dimension (reduces ndim by 1).
        /// </summary>
        public Tensor SliceRow(int dim, int index)
        {
            if (index < 0 || index >= Shape[dim])
                throw new ArgumentException("Index out of bounds");

            return Slice(dim, index, index + 1).Squeeze(dim);
        }

        /// <summary>
        /// Broadcast/expand to a new shape (copies data for simplicity).
        /// </summary>
        public Tensor Expand(params int[] newShape)
        {
            if (newShape.Length != Ndim)
                throw new ArgumentException("Cannot broadcast to different ndim");

            // Verify broadcast compatibility
            for (int i = 0; i < Ndim; i++)
            {
                if (Shape[i] != 1 && Shape[i] != newShape[i])
                    throw new ArgumentException("Broadcast shape incompatible");
            }

            float[] newData = new float[Product(newShape)];
            int[] srcIndices = new int[Ndim];
            int[] newIndices = new int[Ndim];

            for (int flatIdx = 0; flatIdx < Product(newShape); flatIdx++)
            {
                newIndices = UnflatIndex(flatIdx, newShape);
                for (int i = 0; i < Ndim; i++)
                    srcIndices[i] = Shape[i] == 1 ? 0 : newIndices[i];

                int srcFlatIdx = FlatIndex(srcIndices, _strides);
                newData[flatIdx] = Data[srcFlatIdx];
            }

            return new Tensor(newData, newShape);
        }

        /// <summary>
        /// Alias for Reshape.
        /// </summary>
        public Tensor View(params int[] newShape)
        {
            return Reshape(newShape);
        }

        /// <summary>
        /// Create a deep copy of the tensor.
        /// </summary>
        public Tensor Clone()
        {
            return new Tensor((float[])Data.Clone(), Shape);
        }

        /// <summary>
        /// Return self (always contiguous in this implementation).
        /// </summary>
        public Tensor Contiguous()
        {
            return this;
        }

        #endregion

        #region Element Access

        /// <summary>
        /// Get or set element by multi-dimensional index.
        /// </summary>
        public float this[params int[] indices]
        {
            get
            {
                int flatIdx = FlatIndex(indices, _strides);
                return Data[flatIdx];
            }
            set
            {
                int flatIdx = FlatIndex(indices, _strides);
                Data[flatIdx] = value;
            }
        }

        /// <summary>
        /// Fill tensor with a value.
        /// </summary>
        public void Fill(float value)
        {
            for (int i = 0; i < Data.Length; i++)
                Data[i] = value;
        }

        /// <summary>
        /// Copy data from another tensor.
        /// </summary>
        public void CopyFrom(Tensor source)
        {
            if (source.Length != this.Length)
                throw new ArgumentException("Tensors must have same total size");
            Array.Copy(source.Data, Data, Data.Length);
        }

        #endregion

        #region Math Operations

        /// <summary>
        /// Element-wise addition with broadcasting.
        /// </summary>
        public static Tensor operator +(Tensor a, Tensor b)
        {
            return ElementwiseOp(a, b, (x, y) => x + y);
        }

        /// <summary>
        /// Element-wise subtraction with broadcasting.
        /// </summary>
        public static Tensor operator -(Tensor a, Tensor b)
        {
            return ElementwiseOp(a, b, (x, y) => x - y);
        }

        /// <summary>
        /// Element-wise multiplication with broadcasting.
        /// </summary>
        public static Tensor operator *(Tensor a, Tensor b)
        {
            return ElementwiseOp(a, b, (x, y) => x * y);
        }

        /// <summary>
        /// Element-wise division with broadcasting.
        /// </summary>
        public static Tensor operator /(Tensor a, Tensor b)
        {
            return ElementwiseOp(a, b, (x, y) => x / y);
        }

        /// <summary>
        /// Scalar multiplication.
        /// </summary>
        public static Tensor operator *(Tensor a, float b)
        {
            float[] newData = new float[a.Length];
            for (int i = 0; i < a.Length; i++)
                newData[i] = a.Data[i] * b;
            return new Tensor(newData, a.Shape);
        }

        /// <summary>
        /// Scalar multiplication (commutative).
        /// </summary>
        public static Tensor operator *(float a, Tensor b)
        {
            return b * a;
        }

        /// <summary>
        /// Scalar addition.
        /// </summary>
        public static Tensor operator +(Tensor a, float b)
        {
            float[] newData = new float[a.Length];
            for (int i = 0; i < a.Length; i++)
                newData[i] = a.Data[i] + b;
            return new Tensor(newData, a.Shape);
        }

        /// <summary>
        /// Scalar addition (commutative).
        /// </summary>
        public static Tensor operator +(float a, Tensor b)
        {
            return b + a;
        }

        /// <summary>
        /// Scalar subtraction.
        /// </summary>
        public static Tensor operator -(Tensor a, float b)
        {
            float[] newData = new float[a.Length];
            for (int i = 0; i < a.Length; i++)
                newData[i] = a.Data[i] - b;
            return new Tensor(newData, a.Shape);
        }

        /// <summary>
        /// Scalar division (tensor / scalar).
        /// </summary>
        public static Tensor operator /(Tensor a, float b)
        {
            float[] newData = new float[a.Length];
            for (int i = 0; i < a.Length; i++)
                newData[i] = a.Data[i] / b;
            return new Tensor(newData, a.Shape);
        }

        /// <summary>
        /// Scalar division (scalar / tensor).
        /// </summary>
        public static Tensor operator /(float a, Tensor b)
        {
            float[] newData = new float[b.Length];
            for (int i = 0; i < b.Length; i++)
                newData[i] = a / b.Data[i];
            return new Tensor(newData, b.Shape);
        }

        /// <summary>
        /// Scalar subtraction (a - tensor).
        /// </summary>
        public static Tensor operator -(float a, Tensor b)
        {
            float[] newData = new float[b.Length];
            for (int i = 0; i < b.Length; i++)
                newData[i] = a - b.Data[i];
            return new Tensor(newData, b.Shape);
        }

        /// <summary>
        /// Matrix multiplication. Supports 2D x 2D, batched (3D x 3D), 2D x 1D.
        /// </summary>
        public Tensor MatMul(Tensor other)
        {
            if (Ndim == 2 && other.Ndim == 2)
            {
                int m = Shape[0];
                int k = Shape[1];
                int n = other.Shape[1];

                if (k != other.Shape[0])
                    throw new ArgumentException("Incompatible shapes for matmul");

                float[] result = Backend.MatMul2D(Data, m, k, other.Data, k, n);
                return new Tensor(result, new int[] { m, n });
            }
            else if (Ndim == 2 && other.Ndim == 1)
            {
                // 2D x 1D -> 1D
                var other2d = other.Unsqueeze(1);
                var result = MatMul(other2d);
                return result.Squeeze(1);
            }
            else if (Ndim == 3 && other.Ndim == 3)
            {
                // Batched matmul
                int b = Shape[0];
                int m = Shape[1];
                int k = Shape[2];
                int n = other.Shape[2];

                if (other.Shape[0] != b || other.Shape[1] != k)
                    throw new ArgumentException("Incompatible shapes for batched matmul");

                float[] result = new float[b * m * n];
                for (int i = 0; i < b; i++)
                {
                    float[] aMat = new float[m * k];
                    float[] bMat = new float[k * n];
                    Array.Copy(Data, i * m * k, aMat, 0, m * k);
                    Array.Copy(other.Data, i * k * n, bMat, 0, k * n);
                    float[] cMat = Backend.MatMul2D(aMat, m, k, bMat, k, n);
                    Array.Copy(cMat, 0, result, i * m * n, m * n);
                }

                return new Tensor(result, new int[] { b, m, n });
            }
            else
            {
                throw new NotSupportedException("MatMul shape combination not supported");
            }
        }

        /// <summary>
        /// Compute mean along a dimension.
        /// </summary>
        public Tensor Mean(int dim, bool keepdim = false)
        {
            int[] outShape = new int[keepdim ? Ndim : Ndim - 1];
            int outIdx = 0;
            int reduceSize = Shape[dim];

            for (int i = 0; i < Ndim; i++)
            {
                if (i != dim)
                    outShape[outIdx++] = Shape[i];
                else if (keepdim)
                    outShape[outIdx++] = 1;
            }

            float[] outData = new float[Product(outShape)];
            int strideAfter = Product(Shape.Skip(dim + 1).ToArray());
            int strideBefore = Product(Shape.Take(dim).ToArray());

            for (int b = 0; b < strideBefore; b++)
            {
                for (int a = 0; a < strideAfter; a++)
                {
                    float sum = 0;
                    for (int i = 0; i < reduceSize; i++)
                    {
                        int srcIdx = b * reduceSize * strideAfter + i * strideAfter + a;
                        sum += Data[srcIdx];
                    }
                    int dstIdx = b * strideAfter + a;
                    outData[dstIdx] = sum / reduceSize;
                }
            }

            return new Tensor(outData, outShape);
        }

        /// <summary>
        /// Compute global mean.
        /// </summary>
        public float Mean()
        {
            float sum = 0;
            for (int i = 0; i < Length; i++)
                sum += Data[i];
            return sum / Length;
        }

        /// <summary>
        /// Compute sum along a dimension.
        /// </summary>
        public Tensor Sum(int dim, bool keepdim = false)
        {
            int[] outShape = new int[keepdim ? Ndim : Ndim - 1];
            int outIdx = 0;
            int reduceSize = Shape[dim];

            for (int i = 0; i < Ndim; i++)
            {
                if (i != dim)
                    outShape[outIdx++] = Shape[i];
                else if (keepdim)
                    outShape[outIdx++] = 1;
            }

            float[] outData = new float[Product(outShape)];
            int strideAfter = Product(Shape.Skip(dim + 1).ToArray());
            int strideBefore = Product(Shape.Take(dim).ToArray());

            for (int b = 0; b < strideBefore; b++)
            {
                for (int a = 0; a < strideAfter; a++)
                {
                    float sum = 0;
                    for (int i = 0; i < reduceSize; i++)
                    {
                        int srcIdx = b * reduceSize * strideAfter + i * strideAfter + a;
                        sum += Data[srcIdx];
                    }
                    int dstIdx = b * strideAfter + a;
                    outData[dstIdx] = sum;
                }
            }

            return new Tensor(outData, outShape);
        }

        /// <summary>
        /// Compute global sum.
        /// </summary>
        public float Sum()
        {
            float sum = 0;
            for (int i = 0; i < Length; i++)
                sum += Data[i];
            return sum;
        }

        /// <summary>
        /// Compute L2 norm along a dimension or globally.
        /// </summary>
        public Tensor Norm(int dim = -1, bool keepdim = false)
        {
            if (dim < 0)
            {
                // Global norm
                float sum = 0;
                for (int i = 0; i < Length; i++)
                    sum += Data[i] * Data[i];
                return new Tensor(new float[] { (float)Math.Sqrt(sum) }, new int[] { 1 });
            }

            Tensor sq = this * this;
            Tensor summed = sq.Sum(dim, keepdim);

            float[] outData = new float[summed.Length];
            for (int i = 0; i < summed.Length; i++)
                outData[i] = (float)Math.Sqrt(summed.Data[i]);

            return new Tensor(outData, summed.Shape);
        }

        /// <summary>
        /// Element-wise exponential.
        /// </summary>
        public Tensor Exp()
        {
            float[] newData = new float[Length];
            for (int i = 0; i < Length; i++)
                newData[i] = (float)Math.Exp(Data[i]);
            return new Tensor(newData, Shape);
        }

        /// <summary>
        /// Element-wise square root.
        /// </summary>
        public Tensor Sqrt()
        {
            float[] newData = new float[Length];
            for (int i = 0; i < Length; i++)
                newData[i] = (float)Math.Sqrt(Data[i]);
            return new Tensor(newData, Shape);
        }

        /// <summary>
        /// Element-wise sigmoid.
        /// </summary>
        public Tensor Sigmoid()
        {
            float[] newData = new float[Length];
            for (int i = 0; i < Length; i++)
                newData[i] = 1f / (1f + (float)Math.Exp(-Data[i]));
            return new Tensor(newData, Shape);
        }

        /// <summary>
        /// Softmax along a dimension (numerically stable).
        /// </summary>
        public Tensor Softmax(int dim)
        {
            // Find max for numerical stability
            float maxVal = float.MinValue;
            for (int i = 0; i < Length; i++)
                if (Data[i] > maxVal)
                    maxVal = Data[i];

            Tensor shifted = this - maxVal;
            Tensor exped = shifted.Exp();
            Tensor summed = exped.Sum(dim, keepdim: true);
            return exped / summed;
        }

        /// <summary>
        /// Argmax along a dimension. Returns Tensor for higher dims, int[] for 1D.
        /// </summary>
        public object Argmax(int dim = -1)
        {
            if (dim < 0)
                dim = Ndim - 1;

            int[] outShape = new int[Ndim - 1];
            int outIdx = 0;
            for (int i = 0; i < Ndim; i++)
                if (i != dim)
                    outShape[outIdx++] = Shape[i];

            float[] outData = new float[Product(outShape)];
            int strideAfter = Product(Shape.Skip(dim + 1).ToArray());
            int strideBefore = Product(Shape.Take(dim).ToArray());
            int dimSize = Shape[dim];

            for (int b = 0; b < strideBefore; b++)
            {
                for (int a = 0; a < strideAfter; a++)
                {
                    float maxVal = float.MinValue;
                    int maxIdx = 0;
                    for (int i = 0; i < dimSize; i++)
                    {
                        int srcIdx = b * dimSize * strideAfter + i * strideAfter + a;
                        if (Data[srcIdx] > maxVal)
                        {
                            maxVal = Data[srcIdx];
                            maxIdx = i;
                        }
                    }
                    int dstIdx = b * strideAfter + a;
                    outData[dstIdx] = maxIdx;
                }
            }

            if (outShape.Length == 0)
                return (int)outData[0];

            return new Tensor(outData, outShape);
        }

        /// <summary>
        /// Argmax over flattened tensor.
        /// </summary>
        public int ArgmaxFlat()
        {
            float maxVal = float.MinValue;
            int maxIdx = 0;
            for (int i = 0; i < Length; i++)
            {
                if (Data[i] > maxVal)
                {
                    maxVal = Data[i];
                    maxIdx = i;
                }
            }
            return maxIdx;
        }

        /// <summary>
        /// Clamp values between min and max.
        /// </summary>
        public Tensor Clamp(float min, float max)
        {
            float[] newData = new float[Length];
            for (int i = 0; i < Length; i++)
                newData[i] = Math.Min(Math.Max(Data[i], min), max);
            return new Tensor(newData, Shape);
        }

        /// <summary>
        /// Transpose a 2D tensor.
        /// </summary>
        public Tensor T()
        {
            if (Ndim != 2)
                throw new InvalidOperationException("T() only works for 2D tensors");
            return Transpose(0, 1);
        }

        #endregion

        #region Special Operations

        /// <summary>
        /// Fill upper triangle (in-place). Used for causal masks.
        /// </summary>
        public void TriuFill(float value, int diagonal = 0)
        {
            if (Ndim != 2)
                throw new InvalidOperationException("TriuFill only works for 2D tensors");

            int rows = Shape[0];
            int cols = Shape[1];

            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < cols; j++)
                {
                    if (j < i + diagonal)
                    {
                        Data[i * cols + j] = value;
                    }
                }
            }
        }

        /// <summary>
        /// Gather rows by indices. For 2D tensor, returns 2D tensor with gathered rows.
        /// Used for text EOT extraction: x[arange, argmax].
        /// </summary>
        public Tensor GatherRows(int[] indices)
        {
            if (Ndim != 2)
                throw new InvalidOperationException("GatherRows only works for 2D tensors");

            int cols = Shape[1];
            float[] outData = new float[indices.Length * cols];

            for (int i = 0; i < indices.Length; i++)
            {
                int srcRow = indices[i];
                if (srcRow < 0 || srcRow >= Shape[0])
                    throw new ArgumentException("Index out of bounds");
                Array.Copy(Data, srcRow * cols, outData, i * cols, cols);
            }

            return new Tensor(outData, new int[] { indices.Length, cols });
        }

        /// <summary>
        /// Embedding lookup. For 2D weight matrix, look up rows by indices.
        /// If input indices is 2D, returns 3D tensor.
        /// </summary>
        public Tensor EmbeddingLookup(int[] indices)
        {
            if (Ndim != 2)
                throw new InvalidOperationException("EmbeddingLookup only works on 2D weight tensors");

            int embeddingDim = Shape[1];
            float[] outData = new float[indices.Length * embeddingDim];

            for (int i = 0; i < indices.Length; i++)
            {
                int idx = indices[i];
                if (idx < 0 || idx >= Shape[0])
                    throw new ArgumentException("Index out of bounds");
                Array.Copy(Data, idx * embeddingDim, outData, i * embeddingDim, embeddingDim);
            }

            return new Tensor(outData, new int[] { indices.Length, embeddingDim });
        }

        #endregion

        #region Helpers

        /// <summary>
        /// Convert multi-dimensional indices to flat index using strides.
        /// </summary>
        private static int FlatIndex(int[] indices, int[] strides)
        {
            int flatIdx = 0;
            for (int i = 0; i < indices.Length; i++)
                flatIdx += indices[i] * strides[i];
            return flatIdx;
        }

        /// <summary>
        /// Convert flat index to multi-dimensional indices using shape.
        /// </summary>
        private static int[] UnflatIndex(int flatIdx, int[] shape)
        {
            int[] indices = new int[shape.Length];
            int remaining = flatIdx;
            for (int i = shape.Length - 1; i >= 0; i--)
            {
                indices[i] = remaining % shape[i];
                remaining /= shape[i];
            }
            return indices;
        }

        /// <summary>
        /// Compute row-major strides from shape.
        /// </summary>
        private static int[] ComputeStrides(int[] shape)
        {
            int[] strides = new int[shape.Length];
            int stride = 1;
            for (int i = shape.Length - 1; i >= 0; i--)
            {
                strides[i] = stride;
                stride *= shape[i];
            }
            return strides;
        }

        /// <summary>
        /// Compute total number of elements from shape.
        /// </summary>
        private static int Product(int[] shape)
        {
            int prod = 1;
            foreach (int s in shape)
                prod *= s;
            return prod;
        }

        /// <summary>
        /// Compute product of array slice.
        /// </summary>
        private static int Product(IEnumerable<int> shape)
        {
            int prod = 1;
            foreach (int s in shape)
                prod *= s;
            return prod;
        }

        /// <summary>
        /// Element-wise operation with broadcasting support.
        /// </summary>
        private static Tensor ElementwiseOp(Tensor a, Tensor b, Func<float, float, float> op)
        {
            // Broadcast shapes to match
            int outNdim = Math.Max(a.Ndim, b.Ndim);
            int[] aShape = new int[outNdim];
            int[] bShape = new int[outNdim];
            int[] outShape = new int[outNdim];

            // Right-align shapes
            for (int i = 0; i < a.Ndim; i++)
                aShape[outNdim - a.Ndim + i] = a.Shape[i];
            for (int i = 0; i < b.Ndim; i++)
                bShape[outNdim - b.Ndim + i] = b.Shape[i];

            // Compute output shape
            for (int i = 0; i < outNdim; i++)
            {
                int sa = aShape[i] == 0 ? 1 : aShape[i];
                int sb = bShape[i] == 0 ? 1 : bShape[i];
                if (sa == 1)
                    outShape[i] = sb;
                else if (sb == 1)
                    outShape[i] = sa;
                else if (sa == sb)
                    outShape[i] = sa;
                else
                    throw new ArgumentException("Shapes not broadcastable");
            }

            float[] outData = new float[Product(outShape)];
            int[] aIndices = new int[outNdim];
            int[] bIndices = new int[outNdim];
            int[] aStrides = ComputeStrides(aShape);
            int[] bStrides = ComputeStrides(bShape);
            int[] aOldStrides = ComputeStrides(a.Shape);
            int[] bOldStrides = ComputeStrides(b.Shape);

            for (int flatIdx = 0; flatIdx < Product(outShape); flatIdx++)
            {
                int[] outIndices = UnflatIndex(flatIdx, outShape);

                // Compute broadcast indices
                for (int i = 0; i < outNdim; i++)
                {
                    aIndices[i] = aShape[i] == 1 ? 0 : outIndices[i];
                    bIndices[i] = bShape[i] == 1 ? 0 : outIndices[i];
                }

                int aFlatIdx = FlatIndex(aIndices, aStrides);
                int bFlatIdx = FlatIndex(bIndices, bStrides);

                outData[flatIdx] = op(a.Data[aFlatIdx], b.Data[bFlatIdx]);
            }

            return new Tensor(outData, outShape);
        }

        #endregion
    }
}
