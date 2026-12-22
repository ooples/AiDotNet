namespace AiDotNet.Finance.Forecasting;

/// <summary>
/// Reads the output layer of a forecaster that predicts several values per future step (quantile levels, or the
/// parameters of a distribution), and lines its training windows up with it.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class ForecastHead<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>The input as one row per series, [batch, steps]. A rank-1 input is one series.</summary>
    public static Tensor<T> Rows(Tensor<T> input)
    {
        int batch = input.Rank > 1 ? input.Shape[0] : 1;
        return Engine.Reshape(input.Contiguous(), new[] { batch, input.Length / batch });
    }

    /// <summary>The training target as [batch, horizon].</summary>
    /// <exception cref="ArgumentException">The target does not hold one value per series and future step.</exception>
    public static Tensor<T> Targets(Tensor<T> target, int batch, int horizon)
    {
        if (target.Length != batch * horizon)
            throw new ArgumentException(
                $"The target [{string.Join(", ", target.Shape.ToArray())}] must hold {horizon} future values for each of the {batch} series.",
                nameof(target));
        return Engine.Reshape(target.Contiguous(), new[] { batch, horizon });
    }

    /// <summary>One statistic per series as the column [batch, 1].</summary>
    public static Tensor<T> Column(Vector<T> statistics) => new(new[] { statistics.Length, 1 }, statistics);

    /// <summary>The output layer's values [batch, steps x perStep] as [batch, steps, perStep].</summary>
    /// <exception cref="InvalidOperationException">The output layer has another width.</exception>
    public static Tensor<T> Read(Tensor<T> output, int batch, int steps, int perStep, string model)
    {
        if (output.Length != batch * steps * perStep)
            throw WrongWidth(output.Length / Math.Max(1, batch), steps, perStep, model);
        return Engine.Reshape(output, new[] { batch, steps, perStep });
    }

    /// <summary>Throws when the last layer's declared width cannot hold the head, as in a model saved without it.</summary>
    /// <exception cref="InvalidOperationException">The output layer has another width.</exception>
    public static void RequireWidth(IReadOnlyList<ILayer<T>> layers, int steps, int perStep, string model)
    {
        if (layers.Count == 0) return;
        var shape = layers[layers.Count - 1].GetOutputShape();
        int width = shape.Length == 0 ? 0 : shape[shape.Length - 1];
        // A layer that has not seen an input yet may not know its width; Read checks it on the first forward.
        if (width > 0 && width != steps * perStep) throw WrongWidth(width, steps, perStep, model);
    }

    /// <summary>A copy of the levels an option asks the model to train.</summary>
    /// <exception cref="ArgumentException">There are none, one is not between 0 and 1, or they do not increase.</exception>
    public static double[] TrainedLevels(double[]? levels, string option)
    {
        if (levels is null || levels.Length == 0)
            throw new ArgumentException("At least one quantile level is needed.", option);
        for (int k = 0; k < levels.Length; k++)
            if (!(levels[k] > (k == 0 ? 0.0 : levels[k - 1]) && levels[k] < 1.0))
                throw new ArgumentException(
                    $"The quantile levels must increase and lie strictly between 0 and 1, but are {string.Join(", ", levels)}.", option);
        return (double[])levels.Clone();
    }

    /// <summary>The trained level nearest to 0.5: the point forecast.</summary>
    public static int MedianIndex(IReadOnlyList<double> levels)
    {
        int median = 0;
        for (int k = 1; k < levels.Count; k++)
            if (Math.Abs(levels[k] - 0.5) < Math.Abs(levels[median] - 0.5)) median = k;
        return median;
    }

    /// <summary>One column of [batch, steps, perStep] as [batch, steps], recorded for training.</summary>
    public static Tensor<T> Select(Tensor<T> values, int index)
        => Engine.Reshape(
            Engine.TensorNarrow(values, 2, index, 1), new[] { values.Shape[0], values.Shape[1] });

    /// <summary>The error for quantiles asked of an ONNX file, whose output layout is unknown.</summary>
    public static NotSupportedException NoOnnxQuantiles(string model) => new(
        $"This {model} runs an ONNX file and does not support quantile forecasting: only its point forecast is read. "
        + "Pass null for a point forecast, or build the model in native mode.");

    private static InvalidOperationException WrongWidth(int width, int steps, int perStep, string model) => new(
        $"The output layer of this {model} gives {width} values per series, but its published head needs {steps * perStep}: "
        + $"{perStep} for each of {steps} steps. A model saved while {model} had only a point forecast cannot be loaded; "
        + "train it again. A custom layer list must end in a layer of the needed width.");
}
