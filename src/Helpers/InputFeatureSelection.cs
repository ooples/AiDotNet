namespace AiDotNet.Helpers;

/// <summary>
/// The rules every model follows when it is told which columns of its data to use.
/// </summary>
/// <remarks>
/// A model keeps its selection as <c>int[]?</c>, null when it uses every column, and the number of columns of the data it
/// was fitted on, 0 when that is not known. Both are plain fields so that they are saved with the model.
/// </remarks>
internal static class InputFeatureSelection
{
    /// <summary>
    /// Checks a selection: at least one feature, none twice, and only columns the data has.
    /// </summary>
    /// <param name="featureIndices">The selected columns.</param>
    /// <param name="inputFeatures">The number of columns of the data, or 0 when it is not known yet.</param>
    /// <returns>A copy of the selection, in the order given.</returns>
    public static int[] Validate(IEnumerable<int> featureIndices, int inputFeatures)
    {
        if (featureIndices is null) throw new ArgumentNullException(nameof(featureIndices));
        int[] selection = featureIndices.ToArray();
        if (selection.Length == 0) throw new ArgumentException("Select at least one feature.", nameof(featureIndices));
        if (selection.Distinct().Count() != selection.Length)
        {
            throw new ArgumentException("A feature is selected twice.", nameof(featureIndices));
        }

        foreach (int feature in selection)
        {
            if (feature < 0 || (inputFeatures > 0 && feature >= inputFeatures))
            {
                throw new ArgumentOutOfRangeException(nameof(featureIndices), feature, inputFeatures > 0
                    ? $"The data has features 0 to {inputFeatures - 1}."
                    : "A feature index must not be negative.");
            }
        }

        EnsureUnambiguousOrder(selection, inputFeatures);
        return selection;
    }

    // Full and already-selected input have the same width here. There is no way to infer which order it uses.
    private static void EnsureUnambiguousOrder(int[] active, int inputFeatures)
    {
        if (active.Length == inputFeatures && !active.SequenceEqual(Enumerable.Range(0, inputFeatures)))
            throw new ArgumentException("Selecting every feature requires the original column order.", nameof(active));
    }

    /// <summary>
    /// Whether <paramref name="selection"/> asks for what the model already uses.
    /// </summary>
    public static bool IsCurrent(int[] selection, int[]? active, int inputFeatures)
        => active is null ? selection.Length == inputFeatures : selection.SequenceEqual(active);

    /// <summary>The columns in use: the selection, or every column of the data when nothing is selected.</summary>
    public static int[] Active(int[]? active, int inputFeatures)
        => active is null ? Enumerable.Range(0, inputFeatures).ToArray() : (int[])active.Clone();

    /// <summary>Whether data with <paramref name="columns"/> columns still has to be cut to the selection.</summary>
    /// <param name="active">The selection, or null when every column is used.</param>
    /// <param name="columns">The number of columns of the data at hand.</param>
    /// <param name="inputFeatures">The number of columns the full data must have, or 0 when it is not known.</param>
    public static bool NeedsCut(int[]? active, int columns, int inputFeatures)
    {
        if (active is null) return false;
        if (columns == active.Length)
        {
            EnsureUnambiguousOrder(active, inputFeatures);
            return false;
        }
        if (columns <= active.Max() || (inputFeatures > 0 && columns != inputFeatures))
        {
            throw new ArgumentException(
                $"The data has {columns} columns. The model uses {active.Length} selected features: give it those, or all " +
                $"{(inputFeatures > 0 ? inputFeatures.ToString() : "(more than " + active.Max() + ")")} columns.");
        }

        return true;
    }

    /// <summary>The selected columns of <paramref name="data"/>, or the data itself when it needs no cut.</summary>
    /// <remarks>The other columns are never read, so their values do not matter, not even NaN.</remarks>
    public static Matrix<T> Cut<T>(Matrix<T> data, int[]? active, int inputFeatures)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        return active is not null && NeedsCut(active, data.Columns, inputFeatures)
            ? Columns(Tensor<T>.FromMatrix(data), active).ToMatrix()
            : data;
    }

    /// <summary>The selected values of one sample, or the sample itself when it needs no cut.</summary>
    public static Vector<T> Cut<T>(Vector<T> sample, int[]? active, int inputFeatures)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        return active is not null && NeedsCut(active, sample.Length, inputFeatures) ? sample.GetElements(active) : sample;
    }

    /// <summary>The columns <paramref name="active"/> of a rank-2 tensor, in that order.</summary>
    public static Tensor<T> Columns<T>(Tensor<T> data, int[] active)
        => AiDotNetEngine.Current.TensorIndexSelect(data, new Tensor<int>((int[])active.Clone(), new[] { active.Length }), 1);

    /// <summary>
    /// The full width of the input. Reuse a previously known width for preselected data,
    /// or return zero when the selected indices show the original data was wider but its width is unknown.
    /// </summary>
    public static int InputWidth(int[]? active, int columns, int previousWidth)
    {
        if (active is null || columns != active.Length) return columns;
        if (previousWidth > columns) return previousWidth;
        return active.Max() < columns ? columns : 0;
    }

    /// <summary>
    /// Puts values computed for the selected columns back in the places of those columns; the other places hold zero.
    /// </summary>
    /// <param name="values">Rows of one value per selected column.</param>
    /// <param name="active">The selection.</param>
    /// <param name="inputFeatures">The number of columns in each row of the result.</param>
    public static T[] Spread<T>(T[] values, int[] active, int inputFeatures)
    {
        int rows = values.Length / active.Length;
        T zero = MathHelper.GetNumericOperations<T>().Zero;
        var spread = Enumerable.Repeat(zero, rows * inputFeatures).ToArray();
        for (int row = 0; row < rows; row++)
        {
            for (int k = 0; k < active.Length; k++)
            {
                spread[(row * inputFeatures) + active[k]] = values[(row * active.Length) + k];
            }
        }

        return spread;
    }
}
