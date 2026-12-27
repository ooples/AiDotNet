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

    // What replaces a score too large to combine: this many times the detector's largest other training score.
    private const double LimitFactor = 10.0;

    // The same for a detector whose other training scores are all 0.
    private const double LimitWithoutOtherScores = 1.0;

    // A type that reaches further than this can hold the sum of the squares of a million scores of WideRangeShare times the
    // square root of its largest value.
    private const double WideRange = 1e12;
    private const double WideRangeShare = 1e-3;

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
    /// For the training scores [rows, detectors], what replaces a score too large to combine: <see cref="LimitFactor"/> times the
    /// detector's largest other score (<see cref="LimitWithoutOtherScores"/> if that is 0), so it stays a clear outlier next to them. 0 for a detector without such a score.
    /// </summary>
    internal static Vector<T> Limits<T>(Tensor<T> training)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var over = TooLarge(training);
        var others = Engine.TensorMaskedFill(training, Engine.TensorIsNan(training), numOps.Zero);
        others = Engine.TensorWhere(over, Tensor<T>.CreateZeros(new[] { training.Shape[0], training.Shape[1] }), others);
        double[] largest = HostDoubles.Of(Engine.ReduceMax(others, new[] { 0 }, false).ToVector());
        double[] has = HostDoubles.Of(Engine.ReduceMax(over, new[] { 0 }, false).ToVector());
        double most = LargestCombinable<T>();
        var limits = new double[largest.Length];
        for (int d = 0; d < limits.Length; d++)
        {
            if (has[d] > 0.0) limits[d] = largest[d] > 0.0 ? Math.Min(LimitFactor * largest[d], most) : LimitWithoutOtherScores;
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

    /// <summary>
    /// The scores [rows, detectors] of the training rows, standardized by the mean and population standard deviation of each
    /// detector as in PyOD's <c>standardizer</c>, with what <see cref="Standardize{T}"/> needs for other rows.
    /// </summary>
    internal static Tensor<T> FitStandardization<T>(Tensor<T> training, out Vector<T> limits, out Vector<T> mean, out Vector<T> scale)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        limits = Limits(training);
        var bounded = Bound(training, limits, out _);
        var (std, average) = Engine.TensorStdMean(bounded, new[] { 0 }, 0, false);
        mean = average.ToVector();
        scale = Engine.TensorWhere(Engine.TensorEquals(std, numOps.Zero),
            Tensor<T>.CreateOnes(new[] { training.Shape[1] }), std).ToVector();
        return Divide(bounded, mean, scale);
    }

    /// <summary>
    /// Scores [rows, detectors] on the scale of the training rows. <paramref name="beyond"/> marks the rows for
    /// <see cref="Raise{T}"/>.
    /// </summary>
    internal static Tensor<T> Standardize<T>(Tensor<T> scores, Vector<T> limits, Vector<T> mean, Vector<T> scale, out Tensor<T> beyond)
        => Divide(Bound(scores, limits, out beyond), mean, scale);

    private static Tensor<T> Divide<T>(Tensor<T> scores, Vector<T> mean, Vector<T> scale)
        => AnomalyTensorOps.DivideRow(AnomalyTensorOps.SubtractRow(scores, mean.AsTensor()), scale.AsTensor());

    /// <summary>The mean over the detectors of scores [rows, detectors] (PyOD's <c>average</c>).</summary>
    internal static Tensor<T> Mean<T>(Tensor<T> scores)
        => Engine.TensorDivideScalar(Engine.ReduceSum(scores, new[] { 1 }, false),
            MathHelper.GetNumericOperations<T>().FromDouble(scores.Shape[1]));

    /// <summary>The scores of every detector for the same rows, as [rows, detectors].</summary>
    internal static Tensor<T> Stack<T>(IEnumerable<Vector<T>> scores)
        => Engine.TensorStack(scores.Select(s => s.AsTensor()).ToArray(), 1);

    /// <summary>
    /// The scores of the rows a detector was fitted on (PyOD's <c>decision_scores_</c>). A neighbour-based detector leaves each
    /// row out of its own neighbourhood here, which scoring the rows again as new data does not.
    /// </summary>
    internal static Vector<T> OfTraining<T>(IAnomalyDetector<T> detector)
        => ((AnomalyDetectorBase<T>)detector).TrainingScores
            ?? throw new InvalidOperationException("The base detector has not been fitted.");

    private static Tensor<T> TooLarge<T>(Tensor<T> scores)
        => Engine.TensorGreaterThan(scores, MathHelper.GetNumericOperations<T>().FromDouble(LargestCombinable<T>()));

    // The squares of a million scores of this size still add up to a finite number. Types with a small range only leave out
    // the largest value itself.
    private static double LargestCombinable<T>()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double largest = numOps.ToDouble(numOps.MaxValue);
        return largest > WideRange ? Math.Sqrt(largest) * WideRangeShare : largest / 2;
    }
}
