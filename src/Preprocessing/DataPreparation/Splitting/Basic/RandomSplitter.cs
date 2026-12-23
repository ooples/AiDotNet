using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.DataPreparation.Splitting.Basic;

/// <summary>
/// Alias for TrainTestSplitter for users who prefer the "Random" naming convention.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This is exactly the same as TrainTestSplitter.
/// Different libraries use different names for the same operation:
/// - scikit-learn: train_test_split
/// - Some libraries: random_split
/// - AiDotNet: Both TrainTestSplitter and RandomSplitter
/// </para>
/// <para>
/// Use whichever name feels more natural to you!
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RandomSplitter<T> : TrainTestSplitter<T>
{
    /// <summary>
    /// Creates a new random splitter (alias for train/test splitter).
    /// </summary>
    /// <param name="testSize">Proportion for test set. Default is 0.2 (20%).</param>
    /// <param name="shuffle">Whether to shuffle before splitting. Default is true.</param>
    /// <param name="randomSeed">Seed for repeatable splits, or null (the default) to draw a random one, which <see cref="DataSplitterBase{T}.UsedSeed"/> reports.</param>
    public RandomSplitter(double testSize = 0.2, bool shuffle = true, int? randomSeed = null)
        : base(testSize, shuffle, randomSeed)
    {
    }

    /// <inheritdoc/>
    public override string Description => $"Random split ({(1 - 0.2) * 100:F0}% train, {0.2 * 100:F0}% test)";
}
