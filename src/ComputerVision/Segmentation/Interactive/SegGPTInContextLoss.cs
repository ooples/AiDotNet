using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Interactive;

/// <summary>
/// SegGPT's training loss (<c>SegGptLoss</c>; Wang et al. 2023, in-context coloring): the smooth-L1 loss with β = 0.01
/// between the predicted canvas and the mask canvas, averaged over the pixels of the masked patches only (the second half
/// of the patch grid in raster order, the patches the network paints).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The prediction and the target are <c>[B, C, H, W]</c> (or one unbatched <c>[C, H, W]</c>) canvases whose sides are
/// multiples of the patch. Per element the loss is <c>0.5·d²/β</c> where <c>|d| &lt; β</c> and <c>|d| − 0.5·β</c>
/// elsewhere (<c>F.smooth_l1_loss</c>); the sum over the masked pixels of every channel and sample is divided by their
/// count, as <c>(loss * mask).sum() / mask.sum()</c>.
/// </remarks>
internal sealed class SegGPTInContextLoss<T> : LossFunctionBase<T>, AiDotNet.Interfaces.ITensorSampleLoss<T>
{
    private readonly int _patchSize;
    private readonly double _beta;

    /// <summary>Creates the loss for canvases cut into <paramref name="patchSize"/>-pixel patches.</summary>
    internal SegGPTInContextLoss(int patchSize, double beta = 0.01)
    {
        if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize), "The patch side must be positive.");
        if (beta <= 0) throw new ArgumentOutOfRangeException(nameof(beta), "β must be positive.");
        _patchSize = patchSize;
        _beta = beta;
    }

    /// <inheritdoc />
    T AiDotNet.Interfaces.ITensorSampleLoss<T>.Score(Tensor<T> predicted, Tensor<T> target)
    {
        using var scope = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(predicted, target).ToArray()[0];
    }

    /// <remarks>Vectors carry no canvas geometry, so this is the smooth-L1 mean over every element.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        var shape = new[] { predicted.Length };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var loss = SmoothL1(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual));
        return Engine.ReduceMean(loss, new[] { 0 }, keepDims: false).ToArray()[0];
    }

    /// <summary>The constant weights <c>[1, 1, H, W]</c>: 1 on the masked patches' pixels, with their count.</summary>
    [AiDotNet.Attributes.ScalarKernel("Builds the constant masked-pixel weights from the patch layout.")]
    private static (Tensor<T> Weights, int Count) MaskedPixelWeights(int h, int w, int patchSize)
    {
        int gh = h / patchSize, gw = w / patchSize, count = 0;
        var weights = new Tensor<T>(new[] { 1, 1, h, w });
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (SegGPTNetwork<T>.IsMaskedPixel(y, x, patchSize, gh, gw))
                {
                    weights[y * w + x] = MathHelper.GetNumericOperations<T>().One;
                    count++;
                }
        return (weights, count);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (predicted.Rank == 3)
        {
            predicted = Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
            if (target.Rank == 3) target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        if (predicted.Rank != 4)
            throw new ArgumentException($"Expected a canvas [B, C, H, W] or [C, H, W], got rank {predicted.Rank}.", nameof(predicted));
        if (!target.Shape.ToArray().SequenceEqual(predicted.Shape.ToArray()))
            throw new ArgumentException(
                $"The target [{string.Join(", ", target.Shape.ToArray())}] does not match the prediction [{string.Join(", ", predicted.Shape.ToArray())}].",
                nameof(target));
        int c = predicted.Shape[1], h = predicted.Shape[2], w = predicted.Shape[3];
        if (h % _patchSize != 0 || w % _patchSize != 0)
            throw new ArgumentException($"The canvas {h}x{w} is not a whole number of {_patchSize}-pixel patches.", nameof(predicted));

        var (weights, count) = MaskedPixelWeights(h, w, _patchSize);
        var loss = Engine.TensorMultiply(SmoothL1(predicted, target), Engine.TensorBroadcastTo(weights, predicted.Shape.ToArray()));
        var sum = Engine.ReduceSum(loss, new[] { 0, 1, 2, 3 }, keepDims: false);
        // SegGptLoss divides by mask.sum() (modeling_seggpt.py L721-L727): with one mask per image, the mean over every
        // image's masked pixels, so the loss and its gradients do not grow with the batch.
        return Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(1.0 / ((double)count * predicted.Shape[0] * c)));
    }

    private Tensor<T> SmoothL1(Tensor<T> predicted, Tensor<T> target)
    {
        var diff = Engine.TensorSubtract(predicted, target);
        var absolute = Engine.TensorAbs(diff);
        var quadratic = Engine.TensorMultiplyScalar(Engine.TensorMultiply(diff, diff), NumOps.FromDouble(0.5 / _beta));
        var linear = Engine.TensorSubtractScalar(absolute, NumOps.FromDouble(0.5 * _beta));
        return Engine.TensorWhere(Engine.TensorLessThan(absolute, NumOps.FromDouble(_beta)), quadratic, linear);
    }
}
