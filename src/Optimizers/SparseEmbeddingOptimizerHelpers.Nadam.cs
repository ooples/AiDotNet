using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Optimizers;

/// <summary>
/// Sparse scatter helper for Nadam — Adam with Nesterov-style look-ahead.
/// The corrected first-moment is Dozat (2016) Algorithm 8, matching the dense and fused paths:
/// <c>mHat = β1·m_new / (1-β1^(t+1)) + (1-β1)·g / (1-β1^t)</c>; otherwise the math matches Adam.
/// </summary>
internal static partial class SparseEmbeddingOptimizerHelpers
{
    internal static bool TryApplyNadamSparse<T>(
        Tensor<T> param, Tensor<T> m, Tensor<T> v,
        double lr, double b1, double b2, double bc1, double bc1Next, double bc2, double eps, double weightDecay)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (m is null) throw new ArgumentNullException(nameof(m));
        if (v is null) throw new ArgumentNullException(nameof(v));

        var sparseList = DifferentiableOps.GetSparseEmbeddingGradsFor(param);
        if (sparseList is null || sparseList.Count == 0) return false;
        // Bail: multi-chunk advances m/v once per chunk instead of on the summed
        // gradient (Nesterov correction also diverges); non-zero weight decay
        // would skip untouched rows in dense NAdam.
        if (sparseList.Count != 1) return false;
        if (weightDecay != 0.0) return false;
        if (HasDuplicateRows(sparseList)) return false;
        if (param.Rank != 2 || m.Rank != 2 || v.Rank != 2) return false;
        int vocabSize = param.Shape[0];
        int embeddingDim = param.Shape[1];
        if (m.Shape[0] != vocabSize || m.Shape[1] != embeddingDim) return false;
        if (v.Shape[0] != vocabSize || v.Shape[1] != embeddingDim) return false;

        double oneMinusB1 = 1.0 - b1;
        double oneMinusB2 = 1.0 - b2;

        if (typeof(T) == typeof(double))
        {
            ApplyNadamSparseDouble(param, m, v, sparseList, embeddingDim,
                lr, b1, b2, oneMinusB1, oneMinusB2, bc1, bc1Next, bc2, eps, weightDecay);
            return true;
        }
        if (typeof(T) == typeof(float))
        {
            ApplyNadamSparseFloat(param, m, v, sparseList, embeddingDim,
                (float)lr, (float)b1, (float)b2, (float)oneMinusB1, (float)oneMinusB2,
                (float)bc1, (float)bc1Next, (float)bc2, (float)eps, (float)weightDecay);
            return true;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T lrT = ops.FromDouble(lr);
        T b1T = ops.FromDouble(b1), b2T = ops.FromDouble(b2);
        T omB1 = ops.FromDouble(oneMinusB1), omB2 = ops.FromDouble(oneMinusB2);
        T bc1T = ops.FromDouble(bc1), bc1NextT = ops.FromDouble(bc1Next), bc2T = ops.FromDouble(bc2);
        T epsT = ops.FromDouble(eps), wdT = ops.FromDouble(weightDecay);
        bool hasWd = weightDecay > 0.0;
        var paramSpan = param.Data.Span;
        var mSpan = m.Data.Span;
        var vSpan = v.Data.Span;

        foreach (var sparse in sparseList)
        {
            int numIndices = sparse.NumIndices;
            if (numIndices == 0) continue;
            var valuesSpan = sparse.Values.AsSpan();
            var indicesSpan = sparse.Indices.AsSpan();
            for (int k = 0; k < numIndices; k++)
            {
                long row = indicesSpan[k];
                if (row < 0 || row >= vocabSize) continue;
                int paramBase = (int)row * embeddingDim;
                int valBase = k * embeddingDim;

                var g = ReadRow(valuesSpan, valBase, embeddingDim);
                var theta = ReadRow<T>(paramSpan, paramBase, embeddingDim);
                if (hasWd) g = engine.TensorAdd(g, engine.TensorMultiplyScalar(theta, wdT));
                var mOld = ReadRow<T>(mSpan, paramBase, embeddingDim);
                var vOld = ReadRow<T>(vSpan, paramBase, embeddingDim);
                var mNew = engine.TensorAdd(engine.TensorMultiplyScalar(mOld, b1T), engine.TensorMultiplyScalar(g, omB1));
                var vNew = engine.TensorAdd(engine.TensorMultiplyScalar(vOld, b2T), engine.TensorMultiplyScalar(engine.TensorMultiply(g, g), omB2));
                WriteRow(mNew, mSpan, paramBase);
                WriteRow(vNew, vSpan, paramBase);

                // Nesterov look-ahead (Dozat 2016, Alg. 8): mHat = β1·mNew / bc1Next + (1-β1)·g / bc1.
                var mHat = engine.TensorAdd(
                    engine.TensorDivideScalar(engine.TensorMultiplyScalar(mNew, b1T), bc1NextT),
                    engine.TensorDivideScalar(engine.TensorMultiplyScalar(g, omB1), bc1T));
                var vHat = engine.TensorDivideScalar(vNew, bc2T);
                var denom = engine.TensorAddScalar(engine.TensorSqrt(vHat), epsT);
                WriteRow(engine.TensorSubtract(theta, engine.TensorDivide(engine.TensorMultiplyScalar(mHat, lrT), denom)), paramSpan, paramBase);
            }
        }
        return true;
    }

    private static void ApplyNadamSparseDouble<T>(
        Tensor<T> param, Tensor<T> m, Tensor<T> v,
        IReadOnlyList<SparseEmbeddingGradient<T>> sparseList, int embeddingDim,
        double lr, double b1, double b2, double oneMinusB1, double oneMinusB2,
        double bc1, double bc1Next, double bc2, double eps, double weightDecay)
    {
        var paramSpan = ((Tensor<double>)(object)param).Data.Span;
        var mSpan = ((Tensor<double>)(object)m).Data.Span;
        var vSpan = ((Tensor<double>)(object)v).Data.Span;
        bool hasWd = weightDecay > 0.0;
        int vocabSize = paramSpan.Length / embeddingDim;

        foreach (var sparseObj in sparseList)
        {
            var sparse = (SparseEmbeddingGradient<double>)(object)sparseObj;
            int numIndices = sparse.NumIndices;
            if (numIndices == 0) continue;
            var valuesSpan = sparse.Values.Data.Span;
            var indicesSpan = sparse.Indices.AsSpan();
            for (int k = 0; k < numIndices; k++)
            {
                long row = indicesSpan[k];
                if (row < 0 || row >= vocabSize) continue;
                int paramBase = (int)row * embeddingDim;
                int valBase = k * embeddingDim;
                for (int c = 0; c < embeddingDim; c++)
                {
                    double g = valuesSpan[valBase + c];
                    double theta = paramSpan[paramBase + c];
                    if (hasWd) g += weightDecay * theta;
                    double mNew = b1 * mSpan[paramBase + c] + oneMinusB1 * g;
                    double vNew = b2 * vSpan[paramBase + c] + oneMinusB2 * g * g;
                    mSpan[paramBase + c] = mNew;
                    vSpan[paramBase + c] = vNew;
                    double mHat = b1 * mNew / bc1Next + oneMinusB1 * g / bc1;
                    double vHat = vNew / bc2;
                    paramSpan[paramBase + c] = theta - lr * mHat / (Math.Sqrt(vHat) + eps);
                }
            }
        }
    }

    private static void ApplyNadamSparseFloat<T>(
        Tensor<T> param, Tensor<T> m, Tensor<T> v,
        IReadOnlyList<SparseEmbeddingGradient<T>> sparseList, int embeddingDim,
        float lr, float b1, float b2, float oneMinusB1, float oneMinusB2,
        float bc1, float bc1Next, float bc2, float eps, float weightDecay)
    {
        var paramSpan = ((Tensor<float>)(object)param).Data.Span;
        var mSpan = ((Tensor<float>)(object)m).Data.Span;
        var vSpan = ((Tensor<float>)(object)v).Data.Span;
        bool hasWd = weightDecay > 0f;
        int vocabSize = paramSpan.Length / embeddingDim;

        foreach (var sparseObj in sparseList)
        {
            var sparse = (SparseEmbeddingGradient<float>)(object)sparseObj;
            int numIndices = sparse.NumIndices;
            if (numIndices == 0) continue;
            var valuesSpan = sparse.Values.Data.Span;
            var indicesSpan = sparse.Indices.AsSpan();
            for (int k = 0; k < numIndices; k++)
            {
                long row = indicesSpan[k];
                if (row < 0 || row >= vocabSize) continue;
                int paramBase = (int)row * embeddingDim;
                int valBase = k * embeddingDim;
                for (int c = 0; c < embeddingDim; c++)
                {
                    float g = valuesSpan[valBase + c];
                    float theta = paramSpan[paramBase + c];
                    if (hasWd) g += weightDecay * theta;
                    float mNew = b1 * mSpan[paramBase + c] + oneMinusB1 * g;
                    float vNew = b2 * vSpan[paramBase + c] + oneMinusB2 * g * g;
                    mSpan[paramBase + c] = mNew;
                    vSpan[paramBase + c] = vNew;
                    float mHat = b1 * mNew / bc1Next + oneMinusB1 * g / bc1;
                    float vHat = vNew / bc2;
                    paramSpan[paramBase + c] = theta - lr * mHat / ((float)Math.Sqrt(vHat) + eps);
                }
            }
        }
    }
}
