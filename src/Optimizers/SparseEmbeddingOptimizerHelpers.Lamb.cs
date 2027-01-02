using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Optimizers;

/// <summary>
/// Sparse scatter helper for LAMB (You et al., 2020 — Layer-wise Adaptive
/// Moments for Batch training). The trust ratio <c>‖p‖₂ / ‖update‖₂</c> needs
/// the FULL parameter norm — that's one O(paramLen) reduction — but the
/// Adam-style moment update and scaled scatter run only over the touched
/// embedding rows. Since untouched indices have zero update,
/// <c>‖update_sparse‖₂ = ‖update_dense‖₂</c> exactly, so the trust ratio matches
/// the dense LAMB step bit-for-bit (modulo FP roundoff in the reduction order).
/// </summary>
internal static partial class SparseEmbeddingOptimizerHelpers
{
    internal static bool TryApplyLambSparse<T>(
        Tensor<T> param, Tensor<T> m, Tensor<T> v,
        double lr, double b1, double b2, double bc1, double bc2, double eps, double weightDecay)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (m is null) throw new ArgumentNullException(nameof(m));
        if (v is null) throw new ArgumentNullException(nameof(v));

        var sparseList = DifferentiableOps.GetSparseEmbeddingGradsFor(param);
        if (sparseList is null || sparseList.Count == 0) return false;
        // Bail to dense materialization when sparse semantics would diverge:
        //   * Multiple sparse contributions: u-norm is built across each chunk
        //     independently here, not over the summed gradient. The trust ratio
        //     and the per-row Adam update then differ from dense.
        //   * weightDecay != 0: dense LAMB applies decay across every parameter
        //     index even when the gradient is sparse; this helper only touches
        //     the rows in the sparse payload, so untouched rows stop decaying.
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
            ApplyLambSparseDouble(param, m, v, sparseList, embeddingDim,
                lr, b1, b2, oneMinusB1, oneMinusB2, bc1, bc2, eps, weightDecay);
            return MarkWritten(param, m, v);
        }
        if (typeof(T) == typeof(float))
        {
            ApplyLambSparseFloat(param, m, v, sparseList, embeddingDim,
                (float)lr, (float)b1, (float)b2, (float)oneMinusB1, (float)oneMinusB2,
                (float)bc1, (float)bc2, (float)eps, (float)weightDecay);
            return MarkWritten(param, m, v);
        }

        // Generic IEngine fallback.
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T b1T = ops.FromDouble(b1), b2T = ops.FromDouble(b2);
        T omB1 = ops.FromDouble(oneMinusB1), omB2 = ops.FromDouble(oneMinusB2);
        T bc1T = ops.FromDouble(bc1), bc2T = ops.FromDouble(bc2);
        T epsT = ops.FromDouble(eps), wdT = ops.FromDouble(weightDecay);
        bool hasWd = weightDecay > 0.0;
        var paramSpan = param.Data.Span;
        var mSpan = m.Data.Span;
        var vSpan = v.Data.Span;

        // ‖p‖₂ via full reduction.
        double pNorm = Math.Sqrt(SumOfSquares(param));

        // Stage row updates + collect ‖update‖₂² at touched rows.
        int totalRows = 0;
        foreach (var s in sparseList) totalRows += s.NumIndices;
        var rowUpdates = new List<(int ParamBase, Tensor<T> Update)>(totalRows);
        double uNormSq = 0.0;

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
                var mCur = ReadRow<T>(mSpan, paramBase, embeddingDim);
                var vCur = ReadRow<T>(vSpan, paramBase, embeddingDim);
                var mNew = engine.TensorAdd(engine.TensorMultiplyScalar(mCur, b1T), engine.TensorMultiplyScalar(g, omB1));
                var vNew = engine.TensorAdd(engine.TensorMultiplyScalar(vCur, b2T), engine.TensorMultiplyScalar(engine.TensorMultiply(g, g), omB2));
                WriteRow(mNew, mSpan, paramBase);
                WriteRow(vNew, vSpan, paramBase);

                var mHat = engine.TensorDivideScalar(mNew, bc1T);
                var vHat = engine.TensorDivideScalar(vNew, bc2T);
                var u = engine.TensorDivide(mHat, engine.TensorAddScalar(engine.TensorSqrt(vHat), epsT));
                if (hasWd) u = engine.TensorAdd(u, engine.TensorMultiplyScalar(ReadRow<T>(paramSpan, paramBase, embeddingDim), wdT));
                uNormSq += SumOfSquares(u);
                rowUpdates.Add((paramBase, u));
            }
        }
        double uNorm = Math.Sqrt(uNormSq);
        double trustRatio = (pNorm > 0.0 && uNorm > 0.0) ? (pNorm / uNorm) : 1.0;
        T effLr = ops.FromDouble(lr * trustRatio);
        for (int i = 0; i < rowUpdates.Count; i++)
        {
            var (paramBase, u) = rowUpdates[i];
            var theta = ReadRow<T>(paramSpan, paramBase, embeddingDim);
            WriteRow(engine.TensorSubtract(theta, engine.TensorMultiplyScalar(u, effLr)), paramSpan, paramBase);
        }
        return MarkWritten(param, m, v);
    }

    // The sparse step writes the parameter and both moments through their host memory, which does not advance the
    // versions device copies are keyed on. Marking them makes the next dense step upload the new values instead of
    // reading moments (or a parameter) left over from before this step.
    private static bool MarkWritten<T>(Tensor<T> param, Tensor<T> m, Tensor<T> v)
    {
        param.MarkModified();
        m.MarkModified();
        v.MarkModified();
        return true;
    }

    private static void ApplyLambSparseDouble<T>(
        Tensor<T> param, Tensor<T> m, Tensor<T> v,
        IReadOnlyList<SparseEmbeddingGradient<T>> sparseList, int embeddingDim,
        double lr, double b1, double b2, double oneMinusB1, double oneMinusB2,
        double bc1, double bc2, double eps, double weightDecay)
    {
        var paramSpan = ((Tensor<double>)(object)param).Data.Span;
        var mSpan = ((Tensor<double>)(object)m).Data.Span;
        var vSpan = ((Tensor<double>)(object)v).Data.Span;
        bool hasWd = weightDecay > 0.0;
        int vocabSize = paramSpan.Length / embeddingDim;

        // ‖p‖₂.
        double pNormSq = 0.0;
        for (int i = 0; i < paramSpan.Length; i++) pNormSq += paramSpan[i] * paramSpan[i];
        double pNorm = Math.Sqrt(pNormSq);

        int totalSlots = 0;
        foreach (var s in sparseList) totalSlots += s.NumIndices * embeddingDim;
        var updates = new double[totalSlots];
        var positions = new int[totalSlots];
        int writeIdx = 0;
        double uNormSq = 0.0;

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
                    double mCur = mSpan[paramBase + c];
                    double vCur = vSpan[paramBase + c];
                    double mNew = b1 * mCur + oneMinusB1 * g;
                    double vNew = b2 * vCur + oneMinusB2 * g * g;
                    mSpan[paramBase + c] = mNew;
                    vSpan[paramBase + c] = vNew;
                    double mHat = mNew / bc1;
                    double vHat = vNew / bc2;
                    double u = mHat / (Math.Sqrt(vHat) + eps);
                    if (hasWd) u += weightDecay * paramSpan[paramBase + c];
                    updates[writeIdx] = u;
                    positions[writeIdx] = paramBase + c;
                    uNormSq += u * u;
                    writeIdx++;
                }
            }
        }
        double uNorm = Math.Sqrt(uNormSq);
        double trustRatio = (pNorm > 0.0 && uNorm > 0.0) ? (pNorm / uNorm) : 1.0;
        double effLr = lr * trustRatio;
        for (int i = 0; i < writeIdx; i++)
        {
            int p = positions[i];
            paramSpan[p] -= effLr * updates[i];
        }
    }

    private static void ApplyLambSparseFloat<T>(
        Tensor<T> param, Tensor<T> m, Tensor<T> v,
        IReadOnlyList<SparseEmbeddingGradient<T>> sparseList, int embeddingDim,
        float lr, float b1, float b2, float oneMinusB1, float oneMinusB2,
        float bc1, float bc2, float eps, float weightDecay)
    {
        var paramSpan = ((Tensor<float>)(object)param).Data.Span;
        var mSpan = ((Tensor<float>)(object)m).Data.Span;
        var vSpan = ((Tensor<float>)(object)v).Data.Span;
        bool hasWd = weightDecay > 0f;
        int vocabSize = paramSpan.Length / embeddingDim;

        // Norms accumulate in double-precision to avoid catastrophic cancellation
        // on very large embedding tables (vocab×dim → millions of squared float
        // contributions). The actual scatter math runs in float.
        double pNormSq = 0.0;
        for (int i = 0; i < paramSpan.Length; i++) pNormSq += (double)paramSpan[i] * paramSpan[i];
        double pNorm = Math.Sqrt(pNormSq);

        int totalSlots = 0;
        foreach (var s in sparseList) totalSlots += s.NumIndices * embeddingDim;
        var updates = new float[totalSlots];
        var positions = new int[totalSlots];
        int writeIdx = 0;
        double uNormSq = 0.0;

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
                    float mCur = mSpan[paramBase + c];
                    float vCur = vSpan[paramBase + c];
                    float mNew = b1 * mCur + oneMinusB1 * g;
                    float vNew = b2 * vCur + oneMinusB2 * g * g;
                    mSpan[paramBase + c] = mNew;
                    vSpan[paramBase + c] = vNew;
                    float mHat = mNew / bc1;
                    float vHat = vNew / bc2;
                    float u = mHat / ((float)Math.Sqrt(vHat) + eps);
                    if (hasWd) u += weightDecay * paramSpan[paramBase + c];
                    updates[writeIdx] = u;
                    positions[writeIdx] = paramBase + c;
                    uNormSq += (double)u * u;
                    writeIdx++;
                }
            }
        }
        double uNorm = Math.Sqrt(uNormSq);
        double trustRatio = (pNorm > 0.0 && uNorm > 0.0) ? (pNorm / uNorm) : 1.0;
        float effLr = (float)(lr * trustRatio);
        for (int i = 0; i < writeIdx; i++)
        {
            int p = positions[i];
            paramSpan[p] -= effLr * updates[i];
        }
    }
}
