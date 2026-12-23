namespace AiDotNet.Classification.SVM;

/// <summary>The checked training data of a support vector classifier.</summary>
internal sealed class SvmTrainingRows
{
    /// <summary>The rows of the input, one after another.</summary>
    internal double[] Values { get; private set; } = Array.Empty<double>();

    /// <summary>The distinct labels in ascending order.</summary>
    internal double[] Labels { get; private set; } = Array.Empty<double>();

    /// <summary>The position of the label of every row in <see cref="Labels"/>.</summary>
    internal int[] ClassOfRow { get; private set; } = Array.Empty<int>();

    /// <summary>The weight of every row times that of its class, or null when all are one.</summary>
    internal double[]? Weights { get; private set; }

    /// <param name="x">The training rows.</param>
    /// <param name="y">Their labels.</param>
    /// <param name="sampleWeights">A weight per row, or null.</param>
    /// <param name="options">The class weights.</param>
    /// <param name="balanceBySampleWeight">
    /// Whether balanced class weights count the row weights, as scikit-learn does for linear machines, or the rows, as it
    /// does for kernel machines.
    /// </param>
    internal static SvmTrainingRows Create<T>(
        Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights, IClassWeightOptions options, bool balanceBySampleWeight)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        double[] values = Finite(x, nameof(x)), targets = DoubleArrays.From(y);
        if (!targets.All(IsFinite)) throw new ArgumentException("The labels must not be NaN or infinite.", nameof(y));

        double[] labels = targets.Distinct().OrderBy(label => label).ToArray();
        if (labels.Length < 2) throw new ArgumentException("A support vector classifier needs at least two classes.", nameof(y));

        int[] classOfRow = Array.ConvertAll(targets, value => Array.BinarySearch(labels, value));
        double[]? given = sampleWeights is null ? null : TrainingWeights.Validate(sampleWeights, x.Rows, allowNegative: false);
        double[]? weights = TrainingWeights.ForRows(
            given, TrainingWeights.ForClasses(options, labels, classOfRow, balanceBySampleWeight ? given : null), classOfRow,
            allowNegative: false);
        for (int c = 0; c < labels.Length && weights is not null; c++)
        {
            if (!classOfRow.Where((label, row) => label == c && weights[row] > 0.0).Any())
            {
                throw new ArgumentException($"Every row of class {labels[c]} has weight zero.", nameof(sampleWeights));
            }
        }

        return new SvmTrainingRows { Values = values, Labels = labels, ClassOfRow = classOfRow, Weights = weights };
    }

    /// <summary>The entries of a matrix, row by row; throws when one is not a finite number.</summary>
    internal static double[] Finite<T>(Matrix<T> matrix, string name) => Finite(matrix, name, 0, matrix.Rows);

    /// <summary>The entries of some rows of a matrix, row by row; throws when one is not a finite number.</summary>
    internal static double[] Finite<T>(Matrix<T> matrix, string name, int start, int rows)
    {
        double[] values = DoubleArrays.From(matrix, start, rows);
        foreach (double value in values)
        {
            if (!IsFinite(value)) throw new ArgumentException("The input must not contain NaN or infinite values.", name);
        }

        return values;
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
