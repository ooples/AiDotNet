namespace AiDotNet.SelfSupervisedLearning;

/// <summary>What the caller of a training step decides about its views.</summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> You only need this to make the second view yourself, or to repeat a step exactly.</para>
/// </remarks>
public class SelfSupervisedLearningAugmentationContext<T>
{
    /// <summary>Gets or sets a second view made by the caller; the batch itself is the first one then.</summary>
    public Tensor<T>? PrecomputedView { get; set; }

    /// <summary>
    /// Gets or sets small crops made by the caller, each with one crop of every sample, for DINO and iBOT. Null lets the method
    /// cut them, or uses none when <see cref="PrecomputedView"/> is set.
    /// </summary>
    public IReadOnlyList<Tensor<T>>? LocalViews { get; set; }

    /// <summary>
    /// Gets or sets which patches are hidden, for MAE and iBOT: for every image the numbers of its hidden patches, counted row
    /// by row from 0. iBOT takes the images of the first view and then those of the second. Null draws them.
    /// </summary>
    public IReadOnlyList<int[]>? HiddenPatches { get; set; }

    /// <summary>Gets or sets the seed of this step; null takes the one of the settings.</summary>
    public int? Seed { get; set; }
}
