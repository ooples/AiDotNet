using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection;

/// <summary>
/// Engine-backed tensor operations shared across feature selectors.
/// </summary>
internal static class FeatureSelectionEngineOps
{
    /// <summary>
    /// Extracts the specified columns from <paramref name="data"/> into a new matrix.
    /// </summary>
    internal static Matrix<T> SelectColumns<T>(Matrix<T> data, int[] selectedIndices)
    {
        int numRows = data.Rows;
        int numCols = selectedIndices.Length;
        int srcCols = data.Columns;
        for (int j = 0; j < numCols; j++)
        {
            if ((uint)selectedIndices[j] >= (uint)srcCols)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(selectedIndices),
                    $"Column index {selectedIndices[j]} is out of range [0, {srcCols}).");
            }
        }

        if (numRows == 0 || numCols == 0)
        {
            return new Matrix<T>(numRows, numCols);
        }

        var result = new Matrix<T>(numRows, numCols);
        var src = data.AsSpan();
        var dst = result.AsWritableSpan();
        for (int r = 0; r < numRows; r++)
        {
            int srcOffset = r * srcCols;
            int dstOffset = r * numCols;
            for (int j = 0; j < numCols; j++)
            {
                dst[dstOffset + j] = src[srcOffset + selectedIndices[j]];
            }
        }

        return result;
    }

    /// <summary>
    /// Extracts the specified columns from <paramref name="data"/> into a new matrix.
    /// </summary>
    internal static Matrix<T> SelectColumns<T>(Matrix<T> data, List<int> selectedIndices)
    {
        return SelectColumns(data, selectedIndices.ToArray());
    }

    /// <summary>
    /// Computes Pearson correlations between each column of <paramref name="data"/> and <paramref name="target"/>
    /// using vectorized double-precision <see cref="IEngine"/> tensor operations.
    /// </summary>
    internal static double[] ComputePearsonCorrelations<T>(
        IEngine engine,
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

        using var noGrad = new NoGradScope<double>();
        var xTensor = new Tensor<double>(ConversionsHelper.ToDoubles<T>(data.AsSpan()), new[] { n, p });
        var yTensor = new Tensor<double>(ConversionsHelper.ToDoubles<T>(target.AsSpan()), new[] { n });

        var yMean = engine.ReduceMean(yTensor, new[] { 0 }, keepDims: true);
        var yDiff = engine.TensorSubtract(yTensor, engine.TensorBroadcastTo(yMean, new[] { n }));
        var syyTensor = engine.ReduceSum(engine.TensorMultiply(yDiff, yDiff), new[] { 0 }, keepDims: false);
        double syy = syyTensor.Contiguous().AsSpan()[0];
        if (syy <= 1e-10)
        {
            return scores;
        }

        var xMean = engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true);
        var xDiff = engine.TensorSubtract(xTensor, engine.TensorBroadcastTo(xMean, new[] { n, p }));
        var sxxTensor = engine.ReduceSum(engine.TensorMultiply(xDiff, xDiff), new[] { 0 }, keepDims: false);
        var yDiffCol = engine.TensorBroadcastTo(yDiff.Reshape(new[] { n, 1 }), new[] { n, p });
        var sxyTensor = engine.ReduceSum(engine.TensorMultiply(xDiff, yDiffCol), new[] { 0 }, keepDims: false);

        var sxxValues = sxxTensor.Contiguous().AsSpan();
        var sxyValues = sxyTensor.Contiguous().AsSpan();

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
        Matrix<T> data,
        Vector<T> target,
        int[] featureIndices)
    {
        if (featureIndices.Length == 0)
        {
            return double.NegativeInfinity;
        }

        var subset = SelectColumns(data, featureIndices);
        double[] correlations = ComputePearsonCorrelations(engine, subset, target, useAbsoluteValue: true);
        double total = 0.0;
        for (int j = 0; j < correlations.Length; j++)
        {
            total += correlations[j];
        }

        return total / correlations.Length;
    }
}
