namespace AiDotNet.Classification.SVM;

/// <summary>The checked training data of a support vector classifier or another linear classifier.</summary>
internal sealed class SvmTrainingRows<T>
{
    /// <summary>The rows of the input, one after another.</summary>
    internal double[] Values { get; private set; } = Array.Empty<double>();

    /// <summary>The distinct labels in ascending order.</summary>
    internal T[] Labels { get; private set; } = Array.Empty<T>();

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
    internal static SvmTrainingRows<T> Create(
        Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights, IClassWeightOptions options, bool balanceBySampleWeight)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        double[] values = SvmTrainingRows.Finite(x, nameof(x));
        // The solver takes integer class indices. Retain the exact label type for grouping, sorting and prediction.
        var targets = y.ToArray();
        var order = Comparer<T>.Create(MathHelper.GetNumericOperations<T>().Compare);
        var labels = targets.Distinct().OrderBy(label => label, order).ToArray();
        var weightKeys = DoubleArrays.From(new Vector<T>(labels));
        if (!SvmTrainingRows.AllFinite(weightKeys, 0, weightKeys.Length)) throw new ArgumentException("The labels must not be NaN or infinite.", nameof(y));
        if (labels.Length < 2) throw new ArgumentException("A classifier needs at least two classes.", nameof(y));
        if (options.ClassWeightMode == ClassWeightMode.Custom && weightKeys.Distinct().Count() != labels.Length)
            throw new ArgumentException("Custom class weights cannot distinguish these labels as double keys.", nameof(y));

        int[] classOfRow = Array.ConvertAll(targets, value => Array.BinarySearch(labels, value, order));
        double[]? given = sampleWeights is null ? null : TrainingWeights.Validate(sampleWeights, x.Rows, allowNegative: false);
        double[]? weights = TrainingWeights.ForRows(
            given, TrainingWeights.ForClasses(options, weightKeys, classOfRow, balanceBySampleWeight ? given : null), classOfRow,
            allowNegative: false);
        for (int c = 0; c < labels.Length && weights is not null; c++)
        {
            if (!classOfRow.Where((label, row) => label == c && weights[row] > 0.0).Any())
            {
                throw new ArgumentException($"Every row of class {labels[c]} has weight zero.", nameof(sampleWeights));
            }
        }

        return new SvmTrainingRows<T> { Values = values, Labels = labels, ClassOfRow = classOfRow, Weights = weights };
    }
}

/// <summary>Reads the entries of a matrix and checks that they are finite.</summary>
internal static class SvmTrainingRows
{
    /// <summary>The entries of a matrix, row by row; throws when one is not a finite number.</summary>
    internal static double[] Finite<T>(Matrix<T> matrix, string name) => Finite(matrix, name, 0, matrix.Rows);

    /// <summary>The entries of some rows of a matrix, row by row; throws when one is not a finite number.</summary>
    internal static double[] Finite<T>(Matrix<T> matrix, string name, int start, int rows)
    {
        double[] values = DoubleArrays.From(matrix, start, rows);
        DoubleArrays.InBlocks(rows, matrix.Columns, (first, count) =>
        {
            if (!AllFinite(values, first * matrix.Columns, count * matrix.Columns)) throw NotFinite(name);
        });
        return values;
    }

    /// <summary>Throws when an entry of a matrix is not a finite number, without keeping a copy of the matrix.</summary>
    internal static void RequireFinite<T>(Matrix<T> matrix, string name)
    {
        // Pieces that fit in the processor's cache.
        int size = Math.Max(1, (1 << 13) / Math.Max(1, matrix.Columns));
        DoubleArrays.InBlocks(matrix.Rows, matrix.Columns, (first, count) =>
        {
            for (int start = first; start < first + count; start += size)
            {
                double[] values = DoubleArrays.From(matrix, start, Math.Min(size, first + count - start));
                if (!AllFinite(values, 0, values.Length)) throw NotFinite(name);
            }
        });
    }

    private static ArgumentException NotFinite(string name) => new("The input must not contain NaN or infinite values.", name);

    // Zero times a finite number is zero; times NaN or infinity it is NaN, which stays in the sum.
    internal static bool AllFinite(double[] values, int start, int count)
    {
        int width = System.Numerics.Vector<double>.Count, at = start, end = start + count;
        var sums = System.Numerics.Vector<double>.Zero;
        for (; at <= end - width; at += width) sums += new System.Numerics.Vector<double>(values, at) * System.Numerics.Vector<double>.Zero;
        double sum = System.Numerics.Vector.Dot(sums, System.Numerics.Vector<double>.One);
        for (; at < end; at++) sum += values[at] * 0.0;
        return !double.IsNaN(sum);
    }
}
