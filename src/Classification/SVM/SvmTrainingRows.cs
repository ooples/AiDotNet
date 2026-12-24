namespace AiDotNet.Classification.SVM;

/// <summary>The checked training data of a support vector classifier.</summary>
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
        double[] values = Finite(x, nameof(x));
        // The solver takes integer class indices. Retain the exact label type for grouping, sorting and prediction.
        var targets = y.ToArray();
        var order = Comparer<T>.Create(MathHelper.GetNumericOperations<T>().Compare);
        var labels = targets.Distinct().OrderBy(label => label, order).ToArray();
        var weightKeys = DoubleArrays.From(new Vector<T>(labels));
        if (!weightKeys.All(IsFinite)) throw new ArgumentException("The labels must not be NaN or infinite.", nameof(y));
        if (labels.Length < 2) throw new ArgumentException("A support vector classifier needs at least two classes.", nameof(y));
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

    /// <summary>The entries of a matrix, row by row; throws when one is not a finite number.</summary>
    internal static double[] Finite(Matrix<T> matrix, string name)
    {
        double[] values = DoubleArrays.From(matrix);
        foreach (double value in values)
        {
            if (!IsFinite(value)) throw new ArgumentException("The input must not contain NaN or infinite values.", name);
        }

        return values;
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
