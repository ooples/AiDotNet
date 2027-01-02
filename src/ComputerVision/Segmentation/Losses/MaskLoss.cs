using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.Losses;

/// <summary>
/// Binary Cross-Entropy loss for mask prediction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> BCE loss is the standard loss for binary segmentation masks.
/// It computes the cross-entropy between predicted probabilities and binary ground truth.</para>
/// </remarks>
public class MaskBCELoss<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly double _eps;

    /// <summary>
    /// Creates a new mask BCE loss.
    /// </summary>
    /// <param name="eps">Small value for numerical stability.</param>
    public MaskBCELoss(double eps = 1e-7)
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _eps = eps;
    }

    /// <summary>
    /// Computes BCE loss between predicted and target masks.
    /// </summary>
    /// <param name="predicted">Predicted mask probabilities [batch, height, width] or [batch, num_masks, height, width].</param>
    /// <param name="target">Target binary masks.</param>
    /// <returns>Scalar loss value.</returns>
    public T Compute(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted.Length != target.Length)
            throw new ArgumentException("Predicted and target must have same shape");
        if (predicted.Length == 0)
            return _numOps.Zero;

        var engine = AiDotNetEngine.Current;
        var flatShape = new[] { predicted.Length };
        var predDoubles = ConversionsHelper.ToDoubles<T>((predicted.IsContiguous ? predicted : predicted.Contiguous()).AsSpan());
        var targDoubles = ConversionsHelper.ToDoubles<T>((target.IsContiguous ? target : target.Contiguous()).AsSpan());
        using var noGradT = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var predFlat = new Tensor<double>(predDoubles, flatShape);
        var targFlat = new Tensor<double>(targDoubles, flatShape);
        var p = engine.TensorClip(predFlat, _eps, 1.0 - _eps);
        var one = new Tensor<double>(flatShape);
        one.Fill(1.0);
        var oneMinusT = engine.TensorSubtract(one, targFlat);
        var oneMinusP = engine.TensorSubtract(one, p);
        var term1 = engine.TensorMultiply(targFlat, engine.TensorLog(p));
        var term2 = engine.TensorMultiply(oneMinusT, engine.TensorLog(oneMinusP));
        var negLoss = engine.TensorAdd(term1, term2);
        double total = engine.TensorSum(negLoss);

        return _numOps.FromDouble(-total / predicted.Length);
    }
}

/// <summary>
/// Dice loss for mask prediction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Dice loss directly optimizes the Dice coefficient (F1 score),
/// making it better for imbalanced masks where foreground is much smaller than background.</para>
/// </remarks>
public class MaskDiceLoss<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly double _smooth;

    /// <summary>
    /// Creates a new mask Dice loss.
    /// </summary>
    /// <param name="smooth">Smoothing factor to avoid division by zero.</param>
    public MaskDiceLoss(double smooth = 1.0)
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _smooth = smooth;
    }

    /// <summary>
    /// Computes Dice loss between predicted and target masks.
    /// </summary>
    /// <param name="predicted">Predicted mask probabilities.</param>
    /// <param name="target">Target binary masks.</param>
    /// <returns>Scalar loss value (1 - Dice coefficient).</returns>
    public T Compute(Tensor<T> predicted, Tensor<T> target)
    {
        var engine = AiDotNetEngine.Current;
        if (predicted.Length != target.Length)
            throw new ArgumentException("Predicted and target must have same shape");
        if (predicted.Length == 0)
            return _numOps.Zero;
        var flatShape = new[] { predicted.Length };
        var predDoubles = ConversionsHelper.ToDoubles<T>((predicted.IsContiguous ? predicted : predicted.Contiguous()).AsSpan());
        var targDoubles = ConversionsHelper.ToDoubles<T>((target.IsContiguous ? target : target.Contiguous()).AsSpan());
        using var noGradT = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var predFlat = new Tensor<double>(predDoubles, flatShape);
        var targFlat = new Tensor<double>(targDoubles, flatShape);
        double intersection = engine.TensorSum(engine.TensorMultiply(predFlat, targFlat));
        double predSum = engine.TensorSum(engine.TensorMultiply(predFlat, predFlat));
        double targetSum = engine.TensorSum(engine.TensorMultiply(targFlat, targFlat));

        double dice = (2 * intersection + _smooth) / (predSum + targetSum + _smooth);

        return _numOps.FromDouble(1 - dice);
    }
}

/// <summary>
/// Focal loss for mask prediction (addresses class imbalance).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Focal loss down-weights easy examples (confident predictions)
/// and focuses training on hard examples. This helps with the severe class imbalance
/// in instance segmentation where background dominates.</para>
/// </remarks>
public class MaskFocalLoss<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly double _alpha;
    private readonly double _gamma;
    private readonly double _eps;

    /// <summary>
    /// Creates a new mask focal loss.
    /// </summary>
    /// <param name="alpha">Weighting factor for positive class (default 0.25).</param>
    /// <param name="gamma">Focusing parameter (default 2.0).</param>
    public MaskFocalLoss(double alpha = 0.25, double gamma = 2.0, double eps = 1e-7)
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _alpha = alpha;
        _gamma = gamma;
        _eps = eps;
    }

    /// <summary>
    /// Computes focal loss between predicted and target masks.
    /// </summary>
    public T Compute(Tensor<T> predicted, Tensor<T> target)
    {
        var engine = AiDotNetEngine.Current;
        if (predicted.Length != target.Length)
            throw new ArgumentException("Predicted and target must have same shape");
        if (predicted.Length == 0)
            return _numOps.Zero;
        var flatShape = new[] { predicted.Length };
        var predDoubles = ConversionsHelper.ToDoubles<T>((predicted.IsContiguous ? predicted : predicted.Contiguous()).AsSpan());
        var targDoubles = ConversionsHelper.ToDoubles<T>((target.IsContiguous ? target : target.Contiguous()).AsSpan());
        using var noGradT = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var predFlat = new Tensor<double>(predDoubles, flatShape);
        var targFlat = new Tensor<double>(targDoubles, flatShape);
        var p = engine.TensorClip(predFlat, _eps, 1.0 - _eps);
        var one = new Tensor<double>(flatShape);
        one.Fill(1.0);
        var oneMinusT = engine.TensorSubtract(one, targFlat);
        var oneMinusP = engine.TensorSubtract(one, p);
        var pt = engine.TensorAdd(engine.TensorMultiply(targFlat, p), engine.TensorMultiply(oneMinusT, oneMinusP));
        var alphaT = engine.TensorAdd(
            engine.TensorMultiplyScalar(targFlat, _alpha),
            engine.TensorMultiplyScalar(oneMinusT, 1.0 - _alpha));
        var oneMinusPt = engine.TensorSubtract(one, pt);
        var focalWeight = engine.TensorPower(oneMinusPt, _gamma);
        var negLoss = engine.TensorMultiply(engine.TensorMultiply(alphaT, focalWeight), engine.TensorLog(pt));
        double total = engine.TensorSum(negLoss);

        return _numOps.FromDouble(-total / predicted.Length);
    }
}

/// <summary>
/// Combined mask loss using BCE + Dice.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Combining BCE and Dice loss often gives better results
/// than using either alone. BCE provides pixel-level supervision while Dice optimizes
/// the overall mask quality.</para>
/// </remarks>
public class CombinedMaskLoss<T>
{
    private readonly MaskBCELoss<T> _bceLoss;
    private readonly MaskDiceLoss<T> _diceLoss;
    private readonly double _bceWeight;
    private readonly double _diceWeight;
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Creates a combined BCE + Dice loss.
    /// </summary>
    /// <param name="bceWeight">Weight for BCE component.</param>
    /// <param name="diceWeight">Weight for Dice component.</param>
    public CombinedMaskLoss(double bceWeight = 1.0, double diceWeight = 1.0)
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _bceLoss = new MaskBCELoss<T>();
        _diceLoss = new MaskDiceLoss<T>();
        _bceWeight = bceWeight;
        _diceWeight = diceWeight;
    }

    /// <summary>
    /// Computes combined loss.
    /// </summary>
    public T Compute(Tensor<T> predicted, Tensor<T> target)
    {
        double bce = _numOps.ToDouble(_bceLoss.Compute(predicted, target));
        double dice = _numOps.ToDouble(_diceLoss.Compute(predicted, target));

        return _numOps.FromDouble(_bceWeight * bce + _diceWeight * dice);
    }
}
