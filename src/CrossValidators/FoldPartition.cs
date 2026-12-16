namespace AiDotNet.CrossValidators;

/// <summary>
/// Fold assignment shared by the k-fold cross validators, following scikit-learn so that across the folds every
/// row is in a test fold exactly once.
/// </summary>
internal static class FoldPartition
{
    /// <summary>
    /// Splits <paramref name="indices"/> into <paramref name="numberOfFolds"/> contiguous folds (scikit-learn
    /// <c>KFold</c>): the first <c>n % k</c> folds get <c>n / k + 1</c> rows and the rest get <c>n / k</c>.
    /// </summary>
    public static IEnumerable<(int[] trainIndices, int[] testIndices)> Contiguous(int[] indices, int numberOfFolds)
    {
        int n = indices.Length;
        int baseSize = n / numberOfFolds;
        int remainder = n % numberOfFolds;
        int start = 0;
        for (int fold = 0; fold < numberOfFolds; fold++)
        {
            int size = baseSize + (fold < remainder ? 1 : 0);
            var test = new int[size];
            var train = new int[n - size];
            Array.Copy(indices, start, test, 0, size);
            Array.Copy(indices, 0, train, 0, start);
            Array.Copy(indices, start + size, train, start, n - start - size);
            start += size;
            yield return (train, test);
        }
    }

    /// <summary>
    /// Stratified fold assignment (scikit-learn <c>StratifiedKFold</c>): the rows, ordered class by class, are dealt
    /// to the folds round-robin to decide how many rows of each class every fold gets, so each class's fold sizes
    /// differ by at most one, the fold sizes differ by at most one, and a class with fewer than k rows still appears
    /// in <c>min(count, k)</c> folds. Within a class, rows are assigned to folds in the given order.
    /// </summary>
    /// <param name="classMembers">The row indices of each class, classes in order of first appearance.</param>
    /// <param name="totalRows">The number of rows.</param>
    /// <param name="numberOfFolds">The number of folds.</param>
    public static IEnumerable<(int[] trainIndices, int[] testIndices)> Stratified(
        IReadOnlyList<IReadOnlyList<int>> classMembers, int totalRows, int numberOfFolds)
    {
        var testFold = new int[totalRows];
        for (int i = 0; i < testFold.Length; i++)
        {
            testFold[i] = -1;
        }

        int offset = 0;
        foreach (var members in classMembers)
        {
            int position = 0;
            for (int fold = 0; fold < numberOfFolds; fold++)
            {
                // Positions offset .. offset + count - 1 of the class-ordered rows that land in this fold
                int firstInFold = ((fold - offset) % numberOfFolds + numberOfFolds) % numberOfFolds;
                int allocated = firstInFold >= members.Count
                    ? 0
                    : (members.Count - 1 - firstInFold) / numberOfFolds + 1;
                for (int j = 0; j < allocated; j++)
                {
                    testFold[members[position++]] = fold;
                }
            }

            offset += members.Count;
        }

        for (int fold = 0; fold < numberOfFolds; fold++)
        {
            var test = new List<int>();
            var train = new List<int>();
            for (int i = 0; i < totalRows; i++)
            {
                if (testFold[i] == fold)
                {
                    test.Add(i);
                }
                else if (testFold[i] >= 0)
                {
                    train.Add(i);
                }
            }

            yield return ([.. train], [.. test]);
        }
    }

    /// <summary>Shuffles <paramref name="values"/> in place with an unbiased Fisher-Yates permutation.</summary>
    public static void Shuffle(IList<int> values, Random random)
    {
        for (int i = values.Count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }
}
