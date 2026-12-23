using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Helpers;

/// <summary>
/// The rules for sample weights and class weights, shared by every model that takes them. They follow scikit-learn's
/// <c>_check_sample_weight</c> and <c>compute_class_weight</c>.
/// </summary>
internal static class TrainingWeights
{
    /// <summary>The error for a model that cannot use sample weights.</summary>
    public static NotSupportedException NotSupported(object model)
        => new($"{NameOf(model)} does not support sample weights. Remove them, or use a model whose " +
            "SupportsSampleWeights is true.");

    /// <summary>The model's type name without the generic arity ("RidgeRegression", not "RidgeRegression`1").</summary>
    public static string NameOf(object model)
    {
        string name = model.GetType().Name;
        int arity = name.IndexOf('`');
        return arity < 0 ? name : name.Substring(0, arity);
    }

    /// <summary>Checks one weight per row, and returns the weights in double precision.</summary>
    public static double[] Validate<T>(Vector<T> sampleWeights, int rows, bool allowNegative)
    {
        if (sampleWeights is null) throw new ArgumentNullException(nameof(sampleWeights));
        if (sampleWeights.Length != rows)
        {
            throw new ArgumentException(
                $"There are {sampleWeights.Length} sample weights for {rows} rows; give one per row.", nameof(sampleWeights));
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var weights = sampleWeights.Select(numOps.ToDouble).ToArray();
        RequireUsable(weights, allowNegative, nameof(sampleWeights));
        return weights;
    }

    /// <summary>
    /// The weight of each class, in the order of <paramref name="classLabels"/>.
    /// </summary>
    /// <param name="options">The class weight settings.</param>
    /// <param name="classLabels">The distinct labels.</param>
    /// <param name="classOfRow">Each training row's index into <paramref name="classLabels"/>.</param>
    /// <param name="countingWeights">
    /// What each row counts for when classes are balanced, or null to count every row once. scikit-learn passes the
    /// sample weights here for logistic regression and linear SVMs, and not for kernel SVMs, trees or forests.
    /// </param>
    public static double[] ForClasses(
        IClassWeightOptions options, IReadOnlyList<double> classLabels, int[] classOfRow, double[]? countingWeights)
    {
        options.Validate();
        var weights = Enumerable.Repeat(1.0, classLabels.Count).ToArray();
        if (options.ClassWeightMode == ClassWeightMode.Balanced)
        {
            var counts = new double[classLabels.Count];
            double total = 0.0;
            for (int i = 0; i < classOfRow.Length; i++)
            {
                double count = countingWeights is null ? 1.0 : countingWeights[i];
                counts[classOfRow[i]] += count;
                total += count;
            }

            for (int c = 0; c < weights.Length; c++)
            {
                // A class whose rows all weigh 0 takes no part in training, whatever its own weight.
                if (counts[c] != 0.0) weights[c] = total / (classLabels.Count * counts[c]);
            }
        }
        else if (options.ClassWeightMode == ClassWeightMode.Custom && options.ClassWeights is { } byLabel)
        {
            var unlisted = new List<double>();
            for (int c = 0; c < weights.Length; c++)
            {
                if (byLabel.TryGetValue(classLabels[c], out double weight)) weights[c] = weight;
                else unlisted.Add(classLabels[c]);
            }

            // A listed label that does not occur next to an occurring one that is not listed is most likely a typo.
            if (unlisted.Count > 0 && classLabels.Count - unlisted.Count != byLabel.Count)
            {
                throw new ArgumentException(
                    $"ClassWeights lists a label that is not in the training data, and has no weight for " +
                    $"{string.Join(", ", unlisted)}.", nameof(options));
            }
        }

        return weights;
    }

    /// <summary>
    /// Each row's weight: its sample weight times its class's weight. Null when every row weighs 1.
    /// </summary>
    public static double[]? ForRows(double[]? sampleWeights, double[] classWeights, int[] classOfRow, bool allowNegative)
    {
        if (sampleWeights is null && classWeights.All(w => w == 1.0)) return null;
        var rows = new double[classOfRow.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = (sampleWeights is null ? 1.0 : sampleWeights[i]) * classWeights[classOfRow[i]];
        }

        RequireUsable(rows, allowNegative, nameof(classWeights));
        return rows;
    }

    /// <summary>The checks behind <see cref="IClassWeightOptions.Validate"/>.</summary>
    public static void ValidateOptions(IClassWeightOptions options)
    {
        bool hasWeights = options.ClassWeights is { Count: > 0 };
        if (options.ClassWeightMode == ClassWeightMode.Custom && !hasWeights)
        {
            throw new InvalidOperationException("ClassWeightMode.Custom needs at least one entry in ClassWeights.");
        }

        if (options.ClassWeightMode != ClassWeightMode.Custom && hasWeights)
        {
            throw new InvalidOperationException(
                $"ClassWeights is set but ClassWeightMode is {options.ClassWeightMode}. Set it to Custom to use the weights.");
        }

        if (options.ClassWeights is { } weights
            && weights.Values.Any(w => double.IsNaN(w) || double.IsInfinity(w)))
        {
            throw new InvalidOperationException("ClassWeights must be finite.");
        }
    }

    private static void RequireUsable(double[] weights, bool allowNegative, string name)
    {
        bool anyNonZero = false;
        foreach (double weight in weights)
        {
            if (double.IsNaN(weight) || double.IsInfinity(weight))
            {
                throw new ArgumentException("Weights must not be NaN or infinite.", name);
            }

            if (weight < 0.0 && !allowNegative)
            {
                throw new ArgumentException("This model does not accept negative weights.", name);
            }

            anyNonZero |= weight != 0.0;
        }

        if (!anyNonZero) throw new ArgumentException("At least one weight must not be zero.", name);
    }
}
