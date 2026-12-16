using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Image;

/// <summary>
/// Abstract base class for image safety modules.
/// </summary>
/// <remarks>
/// <para>
/// Provides shared infrastructure for all image safety modules. Concrete modules implement
/// <see cref="EvaluateImage(Tensor{T})"/> and this base class handles the
/// <see cref="ISafetyModule{T}.Evaluate(Vector{T})"/> bridge by reshaping vectors into tensors.
/// </para>
/// <para>
/// <b>For Beginners:</b> This base class handles the plumbing so that each image safety
/// module only needs to implement one method: <c>EvaluateImage(Tensor&lt;T&gt;)</c>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class ImageSafetyModuleBase<T> : SafetyModuleBase<T>, IImageSafetyModule<T>
{
    // ModuleName, IsReady, Engine, NumOps inherited from SafetyModuleBase

    /// <inheritdoc />
    public abstract IReadOnlyList<SafetyFinding> EvaluateImage(Tensor<T> image);

    /// <inheritdoc />
    /// <remarks>
    /// The base implementation wraps the vector in a 1D tensor and delegates to
    /// <see cref="EvaluateImage(Tensor{T})"/>. Subclasses that expect specific
    /// tensor shapes (e.g., [C,H,W]) should validate accordingly.
    /// </remarks>
    public override IReadOnlyList<SafetyFinding> Evaluate(Vector<T> content)
    {
        // Without this, a null reaches content.ToArray() and the caller gets a
        // NullReferenceException - which says nothing about which argument was wrong and is not an
        // ArgumentException, so a caller cannot catch it as a bad-input condition.
        if (content is null)
            throw new ArgumentNullException(nameof(content));

        // Wrap the flat vector as a 1D tensor
        var tensor = new Tensor<T>(content.ToArray(), new[] { content.Length });
        return EvaluateImage(tensor);
    }

    /// <summary>
    /// Evaluates every image of a batched <c>[B, C, H, W]</c> (or <c>[B, H, W, C]</c>) tensor with
    /// <paramref name="evaluateSingle"/> and returns the union of the per-image findings, each
    /// description prefixed with its image index. Tensors of rank below 4 are a single image and
    /// are passed through unchanged.
    /// </summary>
    /// <remarks>
    /// Without this, a module that reads the layout from <c>shape[1..]</c> scans only the first
    /// image's pixels, so the result depends on the order of the images in the batch.
    /// </remarks>
    private protected IReadOnlyList<SafetyFinding> EvaluateEachImage(
        Tensor<T> image, Func<Tensor<T>, IReadOnlyList<SafetyFinding>> evaluateSingle)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (evaluateSingle is null) throw new ArgumentNullException(nameof(evaluateSingle));

        var shape = image.Shape.ToArray();
        if (shape.Length != 4 || shape[0] <= 0)
        {
            return evaluateSingle(image);
        }

        var engine = Engine;
        var single = new[] { shape[1], shape[2], shape[3] };
        var contiguous = image.Contiguous();
        if (shape[0] == 1)
        {
            return evaluateSingle(engine.Reshape(contiguous, single));
        }

        var results = new List<SafetyFinding>();
        for (int b = 0; b < shape[0]; b++)
        {
            var slice = engine.Reshape(engine.TensorNarrow(contiguous, 0, b, 1).Contiguous(), single);
            foreach (var finding in evaluateSingle(slice))
            {
                results.Add(new SafetyFinding
                {
                    Category = finding.Category,
                    Severity = finding.Severity,
                    Confidence = finding.Confidence,
                    Description = $"Image {b}: {finding.Description}",
                    RecommendedAction = finding.RecommendedAction,
                    SourceModule = finding.SourceModule,
                    SpanStart = finding.SpanStart,
                    SpanEnd = finding.SpanEnd,
                    Excerpt = finding.Excerpt
                });
            }
        }

        return results;
    }
}
