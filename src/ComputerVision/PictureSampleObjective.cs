using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision;

/// <summary>
/// Runs a vision model's own typed training step on picture samples, for <c>AiModelBuilder.Build(samples)</c>: the one path
/// the object detectors, text detectors, text recognisers and Mask R-CNN share.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class PictureSampleObjective<T>
{
    /// <summary>One picture as <c>[1, channels, height, width]</c>.</summary>
    internal static Tensor<T> SinglePicture(Tensor<T>? image, string model)
    {
        if (image is null) throw new ArgumentException($"A {model} training sample needs a picture.", "samples");
        bool batched = image.Rank == 4;
        if (!(batched && image.Shape[0] == 1) && image.Rank != 3)
        {
            throw new ArgumentException(
                $"A {model} training sample holds one picture, [channels, height, width] or [1, channels, height, width]; got "
                + $"[{string.Join(", ", image.Shape.ToArray())}].", "samples");
        }

        return batched
            ? image
            : AiDotNetEngine.Current.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] });
    }

    /// <summary>
    /// Calls <paramref name="step"/> once per picture size, because pictures of different sizes do not fit in one tensor, and
    /// returns the mean loss per picture.
    /// </summary>
    /// <param name="pictures">Pictures <c>[1, channels, height, width]</c> with their targets.</param>
    /// <param name="step">The model's step on pictures <c>[batch, channels, height, width]</c> and one target per picture.</param>
    /// <param name="lastLoss">Reads the loss the step recorded.</param>
    [AiDotNet.Attributes.ScalarKernel("One scalar loss per step, read once to average it.")]
    internal static T Mean<TTarget>(IReadOnlyList<(Tensor<T> Image, TTarget Target)> pictures,
        Action<Tensor<T>, IReadOnlyList<TTarget>> step, Func<T> lastLoss)
    {
        if (pictures.Count == 0) throw new ArgumentException("A training step needs at least one sample.", nameof(pictures));
        var ops = MathHelper.GetNumericOperations<T>();
        double sum = 0;
        foreach (var size in pictures.GroupBy(picture => string.Join("x", picture.Image.Shape.ToArray())))
        {
            var images = size.Select(picture => picture.Image).ToArray();
            step(images.Length == 1 ? images[0] : AiDotNetEngine.Current.TensorConcatenate(images, 0),
                size.Select(picture => picture.Target).ToList());
            sum += images.Length * ops.ToDouble(lastLoss());
        }

        return ops.FromDouble(sum / pictures.Count);
    }

    /// <summary>The objective's value without recording gradients.</summary>
    internal static T Evaluate<TPrediction, TTarget>(Tensor<T> input, TTarget targets,
        Func<Tensor<T>, TPrediction> forward, Func<TPrediction, TTarget, Tensor<T>> loss)
    {
        using var noGrad = new NoGradScope<T>();
        return loss(forward(input), targets).ToArray()[0];
    }

    /// <summary>The draws of a loss that samples (proposals, denoising queries) while it is evaluated: the same every time.</summary>
    internal static Random CreateEvaluationRandom() => AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0);
}
