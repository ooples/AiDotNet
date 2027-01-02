using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection;

/// <summary>
/// Engine-backed tensor operations shared across feature selectors.
/// </summary>
internal static class FeatureSelectionEngineOps
{
    /// <summary>
    /// Gathers the specified columns from <paramref name="data"/> using <see cref="IEngine.TensorGather{T}"/>.
    /// </summary>
    internal static Matrix<T> SelectColumns<T>(IEngine engine, Matrix<T> data, int[] selectedIndices)
    {
        int numRows = data.Rows;
        int numCols = selectedIndices.Length;
        if (numRows == 0 || numCols == 0)
        {
            return new Matrix<T>(numRows, numCols);
        }

        var indicesTensor = Vector<int>.Wrap(selectedIndices).AsTensor();
        return engine.TensorGather(Tensor<T>.FromMatrix(data), indicesTensor, axis: 1).ToMatrix();
    }

    /// <summary>
    /// Gathers the specified columns from <paramref name="data"/> using <see cref="IEngine.TensorGather{T}"/>.
    /// </summary>
    internal static Matrix<T> SelectColumns<T>(IEngine engine, Matrix<T> data, List<int> selectedIndices)
    {
        return SelectColumns(engine, data, selectedIndices.ToArray());
    }

    /// <summary>
    /// Computes Pearson correlations between each column of <paramref name="data"/> and <paramref name="target"/>
    /// using vectorized <see cref="IEngine"/> tensor operations.
    /// </summary>
    internal static double[] ComputePearsonCorrelations<T>(
        IEngine engine,
        INumericOperations<T> numOps,
        Matrix<T> data,
        Vector<T> target,
        bool useAbsoluteValue)
    {
        int n = data.Rows;
        int p = data.Columns;
        var scores = new double[p];
        if (n == 0 || p == 0)
        {
            return scores;
        }

        var xTensor = Tensor<T>.FromMatrix(data);
        var yTensor = Tensor<T>.FromVector(target);

        var yMean = engine.ReduceMean(yTensor, new[] { 0 }, keepDims: true);
        var yDiff = engine.TensorSubtract(yTensor, engine.TensorBroadcastTo(yMean, new[] { n }));
        var syyTensor = engine.ReduceSum(engine.TensorMultiply(yDiff, yDiff), new[] { 0 }, keepDims: false);
        double syy = numOps.ToDouble(syyTensor.AsSpan()[0]);
        if (syy <= 1e-10)
        {
            return scores;
        }

        var xMean = engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true);
        var xDiff = engine.TensorSubtract(xTensor, engine.TensorBroadcastTo(xMean, new[] { n, p }));
        var sxxTensor = engine.ReduceSum(engine.TensorMultiply(xDiff, xDiff), new[] { 0 }, keepDims: false);
        var yDiffCol = engine.TensorBroadcastTo(yDiff.Reshape(new[] { n, 1 }), new[] { n, p });
        var sxyTensor = engine.ReduceSum(engine.TensorMultiply(xDiff, yDiffCol), new[] { 0 }, keepDims: false);

        double[] sxxValues = ConversionsHelper.ToDoubles<T>(sxxTensor.AsSpan());
        double[] sxyValues = ConversionsHelper.ToDoubles<T>(sxyTensor.AsSpan());

        for (int j = 0; j < p; j++)
        {
            double sxx = sxxValues[j];
            if (sxx > 1e-10)
            {
                double corr = sxyValues[j] / Math.Sqrt(sxx * syy);
                scores[j] = useAbsoluteValue ? Math.Abs(corr) : corr;
            }
        }

        return scores;
    }

    /// <summary>
    /// Computes the average absolute Pearson correlation for the specified subset of columns.
    /// </summary>
    internal static double ComputeAverageAbsolutePearsonCorrelation<T>(
        IEngine engine,
        INumericOperations<T> numOps,
        Matrix<T> data,
        Vector<T> target,
        int[] featureIndices)
    {
        if (featureIndices.Length == 0)
        {
            return double.NegativeInfinity;
        }

        var subset = SelectColumns(engine, data, featureIndices);
        double[] correlations = ComputePearsonCorrelations(engine, numOps, subset, target, useAbsoluteValue: true);
        double total = 0.0;
        for (int j = 0; j < correlations.Length; j++)
        {
            total += correlations[j];
        }

        return total / correlations.Length;
    }
}
