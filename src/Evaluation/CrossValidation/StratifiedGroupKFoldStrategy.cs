using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Evaluation.CrossValidation;

/// <summary>
/// Stratified Group K-Fold: combines stratification and group constraints.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This strategy ensures both:
/// <list type="bullet">
/// <item>Class distribution is preserved in each fold (stratification)</item>
/// <item>Groups are kept together (no leakage between train/validation)</item>
/// </list>
/// </para>
/// <para><b>Example use case:</b> Medical study where:
/// <list type="bullet">
/// <item>Multiple samples from the same patient (group = patient ID)</item>
/// <item>Classes are imbalanced (disease vs. healthy)</item>
/// <item>Need both group integrity and class balance</item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class StratifiedGroupKFoldStrategy<T> : ICrossValidationStrategy<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly int _nFolds;
    private readonly int? _randomSeed;
    private int[]? _groups;

    /// <inheritdoc />
    public string Name => $"Stratified Group {_nFolds}-Fold";
    /// <inheritdoc />
    public string Description => "K-Fold with both stratification and group constraints.";
    /// <inheritdoc />
    public int NumSplits => _nFolds;

    /// <summary>
    /// Initializes Stratified Group K-Fold.
    /// </summary>
    /// <param name="nFolds">Number of folds. Default: 5.</param>
    /// <param name="groups">Group identifiers for each sample.</param>
    /// <param name="randomSeed">Random seed for reproducibility.</param>
    public StratifiedGroupKFoldStrategy(int nFolds = 5, int[]? groups = null, int? randomSeed = null)
    {
        if (nFolds < 2)
            throw new ArgumentException("Number of folds must be at least 2.");
        _nFolds = nFolds;
        _groups = groups;
        _randomSeed = randomSeed;
    }

    /// <summary>
    /// Sets the group identifiers.
    /// </summary>
    public void SetGroups(int[] groups)
    {
        _groups = groups;
    }

    /// <inheritdoc />
    public IEnumerable<(int[] TrainIndices, int[] ValidationIndices)> Split(int dataSize, ReadOnlySpan<T> labels = default)
    {
        if (_groups == null)
            throw new InvalidOperationException("Groups must be set before splitting.");
        if (_groups.Length != dataSize)
            throw new ArgumentException("Groups array must match data size.");

        // Convert span to array for internal processing
        return SplitInternal(dataSize, labels.IsEmpty ? null : labels.ToArray());
    }

    private IEnumerable<(int[] TrainIndices, int[] ValidationIndices)> SplitInternal(int dataSize, T[]? labelsArray)
    {
        var random = _randomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(_randomSeed.Value)
            : RandomHelper.CreateSecureRandom();

        // Get unique groups and their sample indices in a single pass
        var groups = _groups ?? throw new InvalidOperationException("_groups has not been initialized.");
        var groupSamples = new Dictionary<int, List<int>>();
        var uniqueGroups = new List<int>();

        for (int i = 0; i < dataSize; i++)
        {
            int group = groups[i];
            if (!groupSamples.TryGetValue(group, out var list))
            {
                list = new List<int>();
                groupSamples[group] = list;
                uniqueGroups.Add(group);
            }
            list.Add(i);
        }

        int numGroups = uniqueGroups.Count;
        var groupClasses = new int[numGroups];

        // Assign majority class to each group (binary: 1 if label == One, else 0)
        if (labelsArray != null)
        {
            T one = NumOps.One;
            for (int gIdx = 0; gIdx < numGroups; gIdx++)
            {
                var samples = groupSamples[uniqueGroups[gIdx]];
                int zeros = 0;
                int ones = 0;
                int firstClass = 0;
                for (int s = 0; s < samples.Count; s++)
                {
                    int cls = EqualityComparer<T>.Default.Equals(labelsArray[samples[s]], one) ? 1 : 0;
                    if (s == 0) firstClass = cls;
                    if (cls == 1) ones++;
                    else zeros++;
                }

                // Match Dictionary + OrderByDescending tie-break (first-inserted key wins on tie)
                groupClasses[gIdx] = ones > zeros ? 1 : (zeros > ones ? 0 : firstClass);
            }
        }

        // Separate groups by class
        var class0Groups = new List<int>();
        var class1Groups = new List<int>();
        for (int gIdx = 0; gIdx < numGroups; gIdx++)
        {
            if (groupClasses[gIdx] == 0)
                class0Groups.Add(uniqueGroups[gIdx]);
            else
                class1Groups.Add(uniqueGroups[gIdx]);
        }

        var shuffledClass0 = class0Groups.OrderBy(_ => random.Next()).ToList();
        var shuffledClass1 = class1Groups.OrderBy(_ => random.Next()).ToList();

        // Assign groups to folds while maintaining stratification
        var groupToFold = new Dictionary<int, int>(numGroups);
        var foldValCounts = new int[_nFolds];

        // Distribute class 0 groups
        for (int i = 0; i < shuffledClass0.Count; i++)
        {
            int fold = i % _nFolds;
            int g = shuffledClass0[i];
            groupToFold[g] = fold;
            foldValCounts[fold] += groupSamples[g].Count;
        }

        // Distribute class 1 groups
        for (int i = 0; i < shuffledClass1.Count; i++)
        {
            int fold = i % _nFolds;
            int g = shuffledClass1[i];
            groupToFold[g] = fold;
            foldValCounts[fold] += groupSamples[g].Count;
        }

        // Generate folds with exact array allocations
        for (int fold = 0; fold < _nFolds; fold++)
        {
            int valCount = foldValCounts[fold];
            var valIndices = new int[valCount];
            var trainIndices = new int[dataSize - valCount];
            int valPos = 0;
            int trainPos = 0;

            for (int gIdx = 0; gIdx < numGroups; gIdx++)
            {
                int group = uniqueGroups[gIdx];
                var samples = groupSamples[group];
                if (groupToFold[group] == fold)
                {
                    samples.CopyTo(valIndices, valPos);
                    valPos += samples.Count;
                }
                else
                {
                    samples.CopyTo(trainIndices, trainPos);
                    trainPos += samples.Count;
                }
            }

            yield return (trainIndices, valIndices);
        }
    }
}
