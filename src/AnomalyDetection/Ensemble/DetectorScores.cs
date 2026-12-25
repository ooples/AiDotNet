using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Ensemble;

/// <summary>
/// Makes the scores of several detectors safe to combine. A detector reports the largest finite number for a row outside a
/// feature without spread, and some report infinity: sums, means and standard deviations of such scores overflow.
/// </summary>
internal static class DetectorScores
{
    // Above any training row's combined score: over n rows a standardized score is at most sqrt(n - 1), and a weighted mean
    // of them no more. The number also exists in half precision.
    private const double BeyondTraining = 1e4;

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>Infinity becomes the largest finite value; NaN stays.</summary>
    internal static Vector<T> Finite<T>(Vector<T> scores)
    {
        if (scores.Length == 0) return scores;
        T largest = MathHelper.GetNumericOperations<T>().MaxValue;
        var values = scores.AsTensor();
        return Engine.TensorWhere(Engine.TensorGreaterThan(values, largest),
            Engine.Fill(scores.Length, largest).AsTensor(), values).ToVector();
    }

    /// <summary>
    /// For the training scores [rows, detectors], what replaces a score too large to combine: ten times the detector's largest
    /// other score (1 if that is 0), so it stays a clear outlier next to them. 0 for a detector without such a score.
    /// </summary>
    internal static Vector<T> Limits<T>(Tensor<T> training)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var over = TooLarge(training);
        var others = Engine.TensorMaskedFill(training, Engine.TensorIsNan(training), numOps.Zero);
        others = Engine.TensorWhere(over, Tensor<T>.CreateZeros(new[] { training.Shape[0], training.Shape[1] }), others);
        var largest = Engine.ReduceMax(others, new[] { 0 }, false).ToVector();
        var has = Engine.ReduceMax(over, new[] { 0 }, false).ToVector();
        double most = LargestCombinable<T>();
        var limits = new double[largest.Length];
        for (int d = 0; d < limits.Length; d++)
        {
            double other = numOps.ToDouble(largest[d]);
            if (numOps.ToDouble(has[d]) > 0.0) limits[d] = other > 0.0 ? Math.Min(10.0 * other, most) : 1.0;
        }

        return RowDistances.ToVector<T>(limits);
    }

    /// <summary>
    /// The scores [rows, detectors] with every one that is too large replaced by its detector's limit. Without a limit no
    /// training row had such a score, for example in a feature that was constant in training: the score becomes 0 and the row
    /// gets a 1 in <paramref name="beyond"/>, for <see cref="Raise{T}"/>.
    /// </summary>
    internal static Tensor<T> Bound<T>(Tensor<T> scores, Vector<T> limits, out Tensor<T> beyond)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var over = TooLarge(scores);
        var limit = AnomalyTensorOps.BroadcastRow(limits.AsTensor(), scores.Shape[0]);
        beyond = Engine.ReduceMax(Engine.TensorMultiply(over, Engine.TensorEquals(limit, numOps.Zero)), new[] { 1 }, false);
        return Engine.TensorWhere(over, limit, scores);
    }

    /// <summary>Puts the combined standardized scores of the rows marked by <see cref="Bound{T}"/> above those of all training rows.</summary>
    internal static Tensor<T> Raise<T>(Tensor<T> combined, Tensor<T> beyond)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var raised = Engine.TensorAddScalar(Engine.TensorMax(combined, numOps.Zero), numOps.FromDouble(BeyondTraining));
        return Engine.TensorWhere(Engine.TensorGreaterThan(beyond, numOps.Zero), raised, combined);
    }

    private static Tensor<T> TooLarge<T>(Tensor<T> scores)
        => Engine.TensorGreaterThan(scores, MathHelper.GetNumericOperations<T>().FromDouble(LargestCombinable<T>()));

    // The squares of a million scores of this size still add up to a finite number. Types with a small range only leave out
    // the largest value itself.
    private static double LargestCombinable<T>()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double largest = numOps.ToDouble(numOps.MaxValue);
        return largest > 1e12 ? Math.Sqrt(largest) * 1e-3 : largest / 2;
    }
}
