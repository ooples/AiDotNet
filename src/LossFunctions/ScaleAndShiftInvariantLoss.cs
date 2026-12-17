using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.LossFunctions;

/// <summary>
/// The scale-and-shift-invariant depth loss of MiDaS (Ranftl et al., "Towards Robust Monocular Depth Estimation:
/// Mixing Datasets for Zero-shot Cross-dataset Transfer", TPAMI 2020, Sec. 5), as in the reference
/// <c>ScaleAndShiftInvariantLoss</c> (isl-org/MiDaS, <c>loss.py</c>).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// For every image the prediction is first aligned to the target by least squares,
/// <c>(s, t) = argmin sum (s * d + t - d*)^2</c>, which has the closed form of the 2x2 normal equations. The loss is
/// then the batch-based mean squared error of <c>s * d + t</c> against the target, <c>sum r^2 / (2 * M)</c>, plus
/// <c>alpha</c> times the multi-scale gradient-matching term
/// <c>sum_k sum (|grad_x R_k| + |grad_y R_k|) / M_k</c> over <c>scales</c> levels, where <c>R_k</c> is the residual
/// subsampled with step <c>2^k</c>.
/// </para>
/// <para>
/// Because of the alignment, the loss is unchanged when the prediction is scaled by any positive factor or shifted by
/// any constant: a disparity head only has to get the relative structure right, which is what lets MiDaS mix datasets
/// whose depth has unknown scale and shift.
/// </para>
/// <para>
/// <b>Shapes:</b> <c>[H, W]</c>, <c>[B, H, W]</c> or <c>[B, 1, H, W]</c>; each leading index is one image. The vector
/// overload of <see cref="CalculateLoss"/> has no spatial shape, so it treats the values as a single <c>1 x N</c>
/// image; use <see cref="ComputeTapeLoss"/> with the shaped tensors for the gradient term over rows.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.DepthEstimation)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, ExpectedOutput = OutputType.Continuous)]
public class ScaleAndShiftInvariantLoss<T> : LossFunctionBase<T>
{
    private readonly double _alpha;
    private readonly int _scales;

    /// <summary>
    /// Creates the loss.
    /// </summary>
    /// <param name="alpha">Weight of the gradient-matching term (MiDaS: 0.5). Zero gives the pure aligned MSE.</param>
    /// <param name="scales">Number of gradient-matching scales (MiDaS: 4).</param>
    public ScaleAndShiftInvariantLoss(double alpha = 0.5, int scales = 4)
    {
        if (!(alpha >= 0) || double.IsInfinity(alpha))
            throw new ArgumentOutOfRangeException(nameof(alpha), "alpha must be finite and non-negative.");
        if (scales < 1) throw new ArgumentOutOfRangeException(nameof(scales), "At least one scale is required.");
        _alpha = alpha;
        _scales = scales;
    }

    /// <inheritdoc/>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        var shape = new[] { 1, 1, predicted.Length };
        var loss = ComputeTapeLoss(Engine.Reshape(predicted.AsTensor(), shape), Engine.Reshape(actual.AsTensor(), shape));
        return loss.Length == 0 ? NumOps.Zero : loss.GetFlat(0);
    }

    /// <inheritdoc/>
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (predicted.Length != target.Length)
            throw new ArgumentException($"Prediction ({predicted.Length}) and target ({target.Length}) sizes differ.");

        var images = AsImages(predicted);
        var targets = Engine.Reshape(target, images.Shape.ToArray());
        int batch = images.Shape[0], height = images.Shape[1], width = images.Shape[2];
        var imageShape = new[] { batch, 1, 1 };
        var fullShape = new[] { batch, height, width };
        var spatial = new[] { 1, 2 };

        // argmin_{s,t} sum (s d + t - d*)^2 (compute_scale_and_shift with an all-ones mask), solved from centered
        // values: s = cov(d, d*) / var(d), t = mean(d*) - s mean(d). This is the normal-equation solution, but the
        // raw form M sum(d^2) - sum(d)^2 cancels catastrophically for predictions with a large offset (d = 1e8 + [0, 1,
        // 2] gave determinant 0 where the exact value is 6).
        T inverseCount = NumOps.FromDouble(1.0 / ((double)height * width));
        var meanPrediction = Engine.TensorMultiplyScalar(Engine.ReduceSum(images, spatial, keepDims: true), inverseCount);
        var meanTarget = Engine.TensorMultiplyScalar(Engine.ReduceSum(targets, spatial, keepDims: true), inverseCount);
        var centeredPrediction = Engine.TensorSubtract(images, Engine.TensorBroadcastTo(meanPrediction, fullShape));
        var centeredTarget = Engine.TensorSubtract(targets, Engine.TensorBroadcastTo(meanTarget, fullShape));
        var variance = Engine.ReduceSum(Engine.TensorMultiply(centeredPrediction, centeredPrediction), spatial, keepDims: true);
        var covariance = Engine.ReduceSum(Engine.TensorMultiply(centeredPrediction, centeredTarget), spatial, keepDims: true);

        // The determinant M^2 var(d) is zero exactly when the prediction is constant, i.e. max == min - tested exactly,
        // with no absolute offset that would distort a valid but tiny-variance fit (d = 1e-8 [1, 2, 3] is exact). The
        // reference sets s = t = 0 in such singular lanes; elsewhere the variance is used as it is.
        var minusOne = NumOps.FromDouble(-1.0);
        var largest = Engine.ReduceMax(images, spatial, true, out _);
        var smallest = Engine.TensorMultiplyScalar(
            Engine.ReduceMax(Engine.TensorMultiplyScalar(images, minusOne), spatial, true, out _), minusOne);
        var constant = Engine.StopGradient(Engine.TensorEquals(largest, smallest));
        var valid = Engine.TensorSubtract(Tensor<T>.CreateDefault(constant._shape, NumOps.One), constant);
        var safeVariance = Engine.TensorAdd(variance, constant);
        var scale = Engine.TensorMultiply(Engine.TensorDivide(covariance, safeVariance), valid);
        var shift = Engine.TensorMultiply(
            Engine.TensorSubtract(meanTarget, Engine.TensorMultiply(scale, meanPrediction)), valid);

        var aligned = Engine.TensorAdd(
            Engine.TensorMultiply(Engine.TensorBroadcastTo(Engine.Reshape(scale, imageShape), fullShape), images),
            Engine.TensorBroadcastTo(Engine.Reshape(shift, imageShape), fullShape));
        var residual = Engine.TensorSubtract(aligned, targets);

        // MSELoss, batch-based reduction: sum(r^2) / sum(2 M).
        var allAxes = new[] { 0, 1, 2 };
        var squared = Engine.ReduceSum(Engine.TensorMultiply(residual, residual), allAxes, keepDims: false);
        var loss = Engine.TensorMultiplyScalar(squared, NumOps.FromDouble(1.0 / (2.0 * batch * height * width)));

        if (_alpha > 0)
            loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(GradientMatching(residual), NumOps.FromDouble(_alpha)));

        return loss;
    }

    /// <summary>
    /// GradientLoss over <c>scales</c> levels: at step <c>2^k</c>, <c>sum (|R[:, :, 1:] - R[:, :, :-1]| +
    /// |R[:, 1:, :] - R[:, :-1, :]|) / M_k</c>, batch-based.
    /// </summary>
    private Tensor<T> GradientMatching(Tensor<T> residual)
    {
        Tensor<T>? total = null;
        var allAxes = new[] { 0, 1, 2 };
        int fullHeight = residual.Shape[1], fullWidth = residual.Shape[2];
        // Once a level is a single pixel every coarser level is too and has no spatial difference to match, so the
        // pyramid stops there - which also keeps the stride 2^k far from int overflow for any scale count.
        for (int k = 0; k < _scales && k < 31; k++)
        {
            int step = 1 << k;
            if ((fullHeight + step - 1) / step <= 1 && (fullWidth + step - 1) / step <= 1) break;
            var level = Subsample(residual, step);
            int batch = level.Shape[0], height = level.Shape[1], width = level.Shape[2];
            double pixels = (double)batch * height * width;

            Tensor<T>? term = null;
            if (width > 1)
            {
                var gx = Engine.TensorAbs(Engine.TensorSubtract(
                    Engine.TensorNarrow(level, 2, 1, width - 1), Engine.TensorNarrow(level, 2, 0, width - 1)));
                term = Engine.ReduceSum(gx, allAxes, keepDims: false);
            }

            if (height > 1)
            {
                var gy = Engine.TensorAbs(Engine.TensorSubtract(
                    Engine.TensorNarrow(level, 1, 1, height - 1), Engine.TensorNarrow(level, 1, 0, height - 1)));
                var sy = Engine.ReduceSum(gy, allAxes, keepDims: false);
                term = term is null ? sy : Engine.TensorAdd(term, sy);
            }

            if (term is null) continue;
            term = Engine.TensorMultiplyScalar(term, NumOps.FromDouble(1.0 / pixels));
            total = total is null ? term : Engine.TensorAdd(total, term);
        }

        return total ?? Engine.TensorMultiplyScalar(Engine.ReduceSum(residual, allAxes, keepDims: false), NumOps.Zero);
    }

    /// <summary><c>x[:, ::step, ::step]</c>.</summary>
    private Tensor<T> Subsample(Tensor<T> x, int step)
    {
        if (step == 1) return x;
        int rows = (x.Shape[1] + step - 1) / step;
        int cols = (x.Shape[2] + step - 1) / step;
        var rowIndex = new int[rows];
        for (int i = 0; i < rows; i++) rowIndex[i] = i * step;
        var colIndex = new int[cols];
        for (int i = 0; i < cols; i++) colIndex[i] = i * step;
        var picked = Engine.TensorIndexSelect(x, new Tensor<int>(new[] { rows }, new Vector<int>(rowIndex)), 1);
        return Engine.TensorIndexSelect(picked, new Tensor<int>(new[] { cols }, new Vector<int>(colIndex)), 2);
    }

    private Tensor<T> AsImages(Tensor<T> x)
    {
        int rank = x.Shape.Length;
        if (rank == 2) return Engine.Reshape(x, new[] { 1, x.Shape[0], x.Shape[1] });
        if (rank == 3) return x;
        if (rank == 4 && x.Shape[1] == 1) return Engine.Reshape(x, new[] { x.Shape[0], x.Shape[2], x.Shape[3] });
        if (rank == 1) return Engine.Reshape(x, new[] { 1, 1, x.Shape[0] });
        throw new ArgumentException(
            $"ScaleAndShiftInvariantLoss expects [H, W], [B, H, W] or [B, 1, H, W]; got [{string.Join(", ", x.Shape.ToArray())}].");
    }
}
