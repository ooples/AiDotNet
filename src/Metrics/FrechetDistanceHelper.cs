using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Metrics;

/// <summary>
/// Shared Gaussian-statistics math for the Frechet distances (FID, FVD), written with engine ops.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class FrechetDistanceHelper<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static bool CanUseDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal()
        => CanUseDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Sample mean and unbiased covariance (divisor n - 1) of the rows of <paramref name="features"/>.
    /// </summary>
    public static (Vector<T> Mean, Matrix<T> Covariance) ComputeStatistics(Matrix<T> features)
    {
        int numSamples = features.Rows;
        int dim = features.Columns;

        if (numSamples < 2)
        {
            throw new ArgumentException(
                $"Need at least 2 samples to compute covariance, got {numSamples}.",
                nameof(features));
        }

        if (CanUseDirectCpuReal())
        {
            var meanVec = new Vector<T>(dim);
            var covMat = new Matrix<T>(dim, dim);
            if (dim == 0)
            {
                return (meanVec, covMat);
            }

            double invN = 1.0 / numSamples;
            double invNm1 = 1.0 / (numSamples - 1);
            if (typeof(T) == typeof(double))
            {
                double[] meanBuf = ArrayPool<double>.Shared.Rent(dim);
                double[] centeredRow = ArrayPool<double>.Shared.Rent(dim);
                try
                {
                    Array.Clear(meanBuf, 0, dim);
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(features.AsSpan()));
                    for (int r = 0; r < numSamples; r++)
                    {
                        int off = r * dim;
                        for (int c = 0; c < dim; c++) meanBuf[c] += Unsafe.Add(ref xRef, off + c);
                    }

                    ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
                    for (int c = 0; c < dim; c++)
                    {
                        double mv = meanBuf[c] * invN;
                        meanBuf[c] = mv;
                        Unsafe.Add(ref mRef, c) = mv;
                    }

                    ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(covMat.AsWritableSpan()));
                    for (int r = 0; r < numSamples; r++)
                    {
                        int off = r * dim;
                        for (int j = 0; j < dim; j++) centeredRow[j] = Unsafe.Add(ref xRef, off + j) - meanBuf[j];
                        for (int j = 0; j < dim; j++)
                        {
                            double cj = centeredRow[j];
                            int rowOff = j * dim;
                            for (int k = j; k < dim; k++)
                            {
                                Unsafe.Add(ref cRef, rowOff + k) += cj * centeredRow[k];
                            }
                        }
                    }

                    for (int j = 0; j < dim; j++)
                    {
                        int rowOff = j * dim;
                        for (int k = j; k < dim; k++)
                        {
                            double val = Unsafe.Add(ref cRef, rowOff + k) * invNm1;
                            Unsafe.Add(ref cRef, rowOff + k) = val;
                            if (k != j) Unsafe.Add(ref cRef, k * dim + j) = val;
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(meanBuf);
                    ArrayPool<double>.Shared.Return(centeredRow);
                }
            }
            else
            {
                double[] meanBuf = ArrayPool<double>.Shared.Rent(dim);
                double[] centeredRow = ArrayPool<double>.Shared.Rent(dim);
                double[] covBuf = ArrayPool<double>.Shared.Rent(dim * dim);
                try
                {
                    Array.Clear(meanBuf, 0, dim);
                    Array.Clear(covBuf, 0, dim * dim);
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(features.AsSpan()));
                    for (int r = 0; r < numSamples; r++)
                    {
                        int off = r * dim;
                        for (int c = 0; c < dim; c++) meanBuf[c] += Unsafe.Add(ref xRef, off + c);
                    }

                    ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
                    for (int c = 0; c < dim; c++)
                    {
                        double mv = meanBuf[c] * invN;
                        meanBuf[c] = mv;
                        Unsafe.Add(ref mRef, c) = (float)mv;
                    }

                    for (int r = 0; r < numSamples; r++)
                    {
                        int off = r * dim;
                        for (int j = 0; j < dim; j++) centeredRow[j] = Unsafe.Add(ref xRef, off + j) - meanBuf[j];
                        for (int j = 0; j < dim; j++)
                        {
                            double cj = centeredRow[j];
                            int rowOff = j * dim;
                            for (int k = j; k < dim; k++)
                            {
                                covBuf[rowOff + k] += cj * centeredRow[k];
                            }
                        }
                    }

                    ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(covMat.AsWritableSpan()));
                    for (int j = 0; j < dim; j++)
                    {
                        int rowOff = j * dim;
                        for (int k = j; k < dim; k++)
                        {
                            float val = (float)(covBuf[rowOff + k] * invNm1);
                            Unsafe.Add(ref cRef, rowOff + k) = val;
                            if (k != j) Unsafe.Add(ref cRef, k * dim + j) = val;
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(meanBuf);
                    ArrayPool<double>.Shared.Return(centeredRow);
                    ArrayPool<double>.Shared.Return(covBuf);
                }
            }

            return (meanVec, covMat);
        }

        var engine = AiDotNetEngine.Current;
        var data = Tensor<T>.FromMatrix(features);
        var mean = engine.ReduceMean(data, new[] { 0 }, keepDims: true);
        var centered = engine.TensorSubtract(data, engine.TensorBroadcastTo(mean, new[] { numSamples, dim }));

        // Covariance: (1/(n-1)) * centered^T * centered
        var covariance = engine.TensorMultiplyScalar(
            engine.TensorMatMul(engine.TensorTranspose(centered), centered),
            NumOps.FromDouble(1.0 / (numSamples - 1)));

        return (engine.Reshape(mean, new[] { dim }).ToVector(), covariance.ToMatrix());
    }

    /// <summary>
    /// Frechet distance between N(mean1, cov1) and N(mean2, cov2) (Heusel et al. 2017):
    /// ||mean1 - mean2||^2 + Tr(cov1) + Tr(cov2) - 2 Tr(sqrt(cov1 cov2)).
    /// </summary>
    /// <remarks>
    /// Tr(sqrt(cov1 cov2)) is computed as Tr(sqrt(S cov2 S)) with S = sqrt(cov1): the two matrices
    /// are similar, and S cov2 S is symmetric positive semi-definite, so its square root comes from a
    /// symmetric eigendecomposition (the value scipy.linalg.sqrtm gives in pytorch-fid).
    /// </remarks>
    public static T FrechetDistance(Vector<T> mean1, Matrix<T> cov1, Vector<T> mean2, Matrix<T> cov2)
    {
        if (CanUseDirectCpuReal() && mean1.Length == mean2.Length
            && cov1.Rows == cov1.Columns && cov2.Rows == cov2.Columns && cov1.Rows == cov2.Rows
            && cov1.Rows > 0)
        {
            return FrechetDistanceDirect(mean1, cov1, mean2, cov2);
        }

        var engine = AiDotNetEngine.Current;
        var meanDiff = engine.Subtract(mean1, mean2);
        T meanDiffSq = engine.DotProduct(meanDiff, meanDiff);

        var sigma1 = Tensor<T>.FromMatrix(cov1);
        var sigma2 = Tensor<T>.FromMatrix(cov2);
        // The scale below skips NaN (max(NaN, x) is x), and an all-NaN covariance would then look like a zero
        // one and return the mean term alone. A NaN covariance has no distance: report NaN.
        if (engine.TensorCountNonzero(engine.TensorIsNan(sigma1)) > 0
            || engine.TensorCountNonzero(engine.TensorIsNan(sigma2)) > 0)
            return NumOps.FromDouble(double.NaN);
        // A common covariance scale prevents the sandwich product from underflowing or overflowing.
        T scale = MathHelper.Max(engine.TensorMaxValue(engine.TensorAbs(sigma1)),
            engine.TensorMaxValue(engine.TensorAbs(sigma2)));
        if (!NumOps.GreaterThan(scale, NumOps.Zero)) return meanDiffSq;
        var divisor = Tensor<T>.CreateDefault(sigma1.Shape.ToArray(), scale);
        sigma1 = engine.TensorDivide(sigma1, divisor);
        sigma2 = engine.TensorDivide(sigma2, divisor);
        T traceCov = NumOps.Add(engine.TensorTrace(sigma1), engine.TensorTrace(sigma2));
        var sqrtSigma1 = SymmetricSquareRoot(sigma1);
        var inner = engine.TensorMatMul(engine.TensorMatMul(sqrtSigma1, sigma2), sqrtSigma1);
        var (innerEigenvalues, _) = ScaledEigh(inner);
        T traceSqrtProduct = engine.TensorSum(engine.TensorSqrt(engine.TensorClampMin(innerEigenvalues, NumOps.Zero)));
        T covarianceDistance = NumOps.Subtract(traceCov, NumOps.Multiply(NumOps.FromDouble(2.0), traceSqrtProduct));
        return NumOps.Add(meanDiffSq, NumOps.Multiply(scale, MathHelper.Max(NumOps.Zero, covarianceDistance)));
    }

    private static T FrechetDistanceDirect(Vector<T> mean1, Matrix<T> cov1, Vector<T> mean2, Matrix<T> cov2)
    {
        int n = cov1.Rows;
        int nn = n * n;
        int d = mean1.Length;
        double meanDiffSq = 0.0;
        double maxAbs1 = 0.0;
        double maxAbs2 = 0.0;
        bool hasNaN = false;

        if (typeof(T) == typeof(double))
        {
            ref double m1Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mean1.AsSpan()));
            ref double m2Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mean2.AsSpan()));
            for (int i = 0; i < d; i++)
            {
                double diff = Unsafe.Add(ref m1Ref, i) - Unsafe.Add(ref m2Ref, i);
                meanDiffSq += diff * diff;
            }

            ref double c1Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cov1.AsSpan()));
            ref double c2Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cov2.AsSpan()));
            for (int i = 0; i < nn; i++)
            {
                double v1 = Unsafe.Add(ref c1Ref, i);
                double v2 = Unsafe.Add(ref c2Ref, i);
                if (double.IsNaN(v1) || double.IsNaN(v2)) { hasNaN = true; break; }
                double a1 = Math.Abs(v1);
                double a2 = Math.Abs(v2);
                if (a1 > maxAbs1) maxAbs1 = a1;
                if (a2 > maxAbs2) maxAbs2 = a2;
            }
        }
        else
        {
            ref float m1Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mean1.AsSpan()));
            ref float m2Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mean2.AsSpan()));
            for (int i = 0; i < d; i++)
            {
                double diff = Unsafe.Add(ref m1Ref, i) - Unsafe.Add(ref m2Ref, i);
                meanDiffSq += diff * diff;
            }

            ref float c1Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cov1.AsSpan()));
            ref float c2Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cov2.AsSpan()));
            for (int i = 0; i < nn; i++)
            {
                float v1 = Unsafe.Add(ref c1Ref, i);
                float v2 = Unsafe.Add(ref c2Ref, i);
                if (float.IsNaN(v1) || float.IsNaN(v2)) { hasNaN = true; break; }
                double a1 = Math.Abs(v1);
                double a2 = Math.Abs(v2);
                if (a1 > maxAbs1) maxAbs1 = a1;
                if (a2 > maxAbs2) maxAbs2 = a2;
            }
        }

        if (hasNaN) return NumOps.FromDouble(double.NaN);
        double scale = maxAbs1 >= maxAbs2 ? maxAbs1 : maxAbs2;
        if (!(scale > 0.0)) return NumOps.FromDouble(meanDiffSq);

        double traceCov = 0.0;
        var sigma1Norm = new Tensor<T>(new[] { n, n });
        double s1RelScale = maxAbs1 / scale;
        bool s1NonZero = s1RelScale > 0.0;
        double[]? s2Buf = ArrayPool<double>.Shared.Rent(nn);
        double[]? sqrtBuf = ArrayPool<double>.Shared.Rent(nn);
        double[]? tmpBuf = ArrayPool<double>.Shared.Rent(nn);
        double[]? innerBuf = ArrayPool<double>.Shared.Rent(nn);
        try
        {
            if (typeof(T) == typeof(double))
            {
                ref double c1Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cov1.AsSpan()));
                ref double c2Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cov2.AsSpan()));
                ref double s1Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sigma1Norm.AsWritableSpan()));
                for (int i = 0; i < nn; i++)
                {
                    if (s1NonZero) Unsafe.Add(ref s1Ref, i) = Unsafe.Add(ref c1Ref, i) / maxAbs1;
                    s2Buf[i] = Unsafe.Add(ref c2Ref, i) / scale;
                }

                for (int i = 0; i < n; i++)
                {
                    traceCov += Unsafe.Add(ref c1Ref, i * n + i) / scale + s2Buf[i * n + i];
                }
            }
            else
            {
                ref float c1Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cov1.AsSpan()));
                ref float c2Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cov2.AsSpan()));
                ref float s1Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sigma1Norm.AsWritableSpan()));
                for (int i = 0; i < nn; i++)
                {
                    if (s1NonZero) Unsafe.Add(ref s1Ref, i) = (float)(Unsafe.Add(ref c1Ref, i) / maxAbs1);
                    s2Buf[i] = Unsafe.Add(ref c2Ref, i) / scale;
                }

                for (int i = 0; i < n; i++)
                {
                    traceCov += Unsafe.Add(ref c1Ref, i * n + i) / scale + s2Buf[i * n + i];
                }
            }

            if (!s1NonZero || !(maxAbs2 > 0.0))
            {
                double covDistZero = traceCov > 0.0 ? traceCov : 0.0;
                return NumOps.FromDouble(meanDiffSq + scale * covDistZero);
            }

            var (eVals, eVecs) = LinalgDispatch<T>.Eigh(sigma1Norm);
            double[] sqrtVals = ArrayPool<double>.Shared.Rent(n);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    ref double evRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(eVals.AsSpan()));
                    for (int k = 0; k < n; k++)
                    {
                        double lam = Unsafe.Add(ref evRef, k) * s1RelScale;
                        sqrtVals[k] = lam > 0.0 ? Math.Sqrt(lam) : 0.0;
                    }

                    ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(eVecs.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int iOff = i * n;
                        for (int k = 0; k < n; k++) tmpBuf[iOff + k] = Unsafe.Add(ref vRef, iOff + k) * sqrtVals[k];
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int iOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            int jOff = j * n;
                            double sum = 0.0;
                            for (int k = 0; k < n; k++) sum += tmpBuf[iOff + k] * Unsafe.Add(ref vRef, jOff + k);
                            sqrtBuf[iOff + j] = sum;
                        }
                    }
                }
                else
                {
                    ref float evRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(eVals.AsSpan()));
                    for (int k = 0; k < n; k++)
                    {
                        double lam = Unsafe.Add(ref evRef, k) * s1RelScale;
                        sqrtVals[k] = lam > 0.0 ? Math.Sqrt(lam) : 0.0;
                    }

                    ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(eVecs.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int iOff = i * n;
                        for (int k = 0; k < n; k++) tmpBuf[iOff + k] = Unsafe.Add(ref vRef, iOff + k) * sqrtVals[k];
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int iOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            int jOff = j * n;
                            double sum = 0.0;
                            for (int k = 0; k < n; k++) sum += tmpBuf[iOff + k] * Unsafe.Add(ref vRef, jOff + k);
                            sqrtBuf[iOff + j] = sum;
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(sqrtVals);
            }

            // tmpBuf = sqrtBuf @ s2Buf
            for (int i = 0; i < n; i++)
            {
                int iOff = i * n;
                for (int j = 0; j < n; j++)
                {
                    double sum = 0.0;
                    for (int k = 0; k < n; k++) sum += sqrtBuf[iOff + k] * s2Buf[k * n + j];
                    tmpBuf[iOff + j] = sum;
                }
            }

            // innerBuf = tmpBuf @ sqrtBuf (reuse sigma1Norm tensor for Eigh)
            double innerMax = 0.0;
            for (int i = 0; i < n; i++)
            {
                int iOff = i * n;
                for (int j = 0; j < n; j++)
                {
                    double sum = 0.0;
                    for (int k = 0; k < n; k++) sum += tmpBuf[iOff + k] * sqrtBuf[k * n + j];
                    innerBuf[iOff + j] = sum;
                    double a = Math.Abs(sum);
                    if (a > innerMax) innerMax = a;
                }
            }

            double traceSqrtProduct = 0.0;
            if (innerMax > 0.0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double s1Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sigma1Norm.AsWritableSpan()));
                    for (int i = 0; i < nn; i++) Unsafe.Add(ref s1Ref, i) = innerBuf[i] / innerMax;
                }
                else
                {
                    ref float s1Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sigma1Norm.AsWritableSpan()));
                    for (int i = 0; i < nn; i++) Unsafe.Add(ref s1Ref, i) = (float)(innerBuf[i] / innerMax);
                }

                var (innerVals, _) = LinalgDispatch<T>.Eigh(sigma1Norm);
                if (typeof(T) == typeof(double))
                {
                    ref double ivRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(innerVals.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double lam = Unsafe.Add(ref ivRef, i) * innerMax;
                        if (lam > 0.0) traceSqrtProduct += Math.Sqrt(lam);
                    }
                }
                else
                {
                    ref float ivRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(innerVals.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double lam = Unsafe.Add(ref ivRef, i) * innerMax;
                        if (lam > 0.0) traceSqrtProduct += Math.Sqrt(lam);
                    }
                }
            }

            double covarianceDistance = traceCov - 2.0 * traceSqrtProduct;
            if (covarianceDistance < 0.0) covarianceDistance = 0.0;
            return NumOps.FromDouble(meanDiffSq + scale * covarianceDistance);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(s2Buf);
            ArrayPool<double>.Shared.Return(sqrtBuf);
            ArrayPool<double>.Shared.Return(tmpBuf);
            ArrayPool<double>.Shared.Return(innerBuf);
        }
    }

    /// <summary>
    /// V diag(sqrt(max(lambda, 0))) V^T for a symmetric matrix with eigendecomposition V diag(lambda) V^T.
    /// </summary>
    private static Tensor<T> SymmetricSquareRoot(Tensor<T> matrix)
    {
        var engine = AiDotNetEngine.Current;
        var (eigenvalues, eigenvectors) = ScaledEigh(matrix);
        int n = eigenvalues.Length;
        var sqrtEigenvalues = engine.TensorSqrt(engine.TensorClampMin(eigenvalues, NumOps.Zero));
        var scaledVectors = engine.TensorMultiply(eigenvectors,
            engine.TensorBroadcastTo(engine.Reshape(sqrtEigenvalues, new[] { 1, n }), new[] { n, n }));
        return engine.TensorMatMul(scaledVectors, engine.TensorTranspose(eigenvectors));
    }

    /// <summary>
    /// Symmetric eigendecomposition of the matrix divided by its largest absolute entry, with the
    /// eigenvalues scaled back.
    /// </summary>
    /// <remarks>
    /// The eigensolver's convergence threshold is absolute (1e-12), so a matrix whose entries are all far
    /// below it (covariances of tiny features) would skip every rotation; normalizing first makes the
    /// threshold relative. Numeric types the solver does not support (for example decimal) are
    /// decomposed in double, the solver's widest type, and converted back.
    /// </remarks>
    private static (Tensor<T> Values, Tensor<T> Vectors) ScaledEigh(Tensor<T> matrix)
    {
        var engine = AiDotNetEngine.Current;
        int n = matrix.Shape[0];
        T scale = engine.TensorMaxValue(engine.TensorAbs(matrix));
        if (!NumOps.GreaterThan(scale, NumOps.Zero))
        {
            // The zero matrix: every eigenvalue is 0 and any orthonormal basis is an eigenbasis.
            return (new Tensor<T>(new[] { n }), Tensor<T>.FromMatrix(Matrix<T>.CreateIdentity(n)));
        }

        var normalized = engine.TensorDivide(matrix, Tensor<T>.CreateDefault(matrix.Shape.ToArray(), scale));
        Tensor<T> values;
        Tensor<T> vectors;
        if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
        {
            (values, vectors) = LinalgDispatch<T>.Eigh(normalized);
        }
        else
        {
            var (doubleValues, doubleVectors) = LinalgDispatch<double>.Eigh(normalized.Cast<double>());
            values = doubleValues.Cast<T>();
            vectors = doubleVectors.Cast<T>();
        }

        return (engine.TensorMultiplyScalar(values, scale), vectors);
    }

    /// <summary>
    /// Row of FeatureDimension features: the first min(output length, featureDimension) network outputs,
    /// zero-padded when the network returns fewer.
    /// </summary>
    public static Vector<T> FeatureRow(Tensor<T> output, int featureDimension)
    {
        if (CanUseDirectCpu() && IsDense(output) && featureDimension >= 0)
        {
            var result = new Vector<T>(featureDimension);
            int copyCount = Math.Min(output.Length, featureDimension);
            if (copyCount > 0)
            {
                output.AsSpan().Slice(0, copyCount).CopyTo(result.AsWritableSpan());
            }

            return result;
        }

        int featureCount = Math.Min(output.Length, featureDimension);
        var row = featureCount > 0
            ? AiDotNetEngine.Current.Reshape(output, new[] { output.Length }).ToVector().GetSubVector(0, featureCount)
            : new Vector<T>(0);
        return featureCount < featureDimension
            ? Vector<T>.Concatenate(row, new Vector<T>(featureDimension - featureCount))
            : row;
    }
}
