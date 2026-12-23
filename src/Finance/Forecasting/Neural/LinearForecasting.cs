using AiDotNet.Extensions;

namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>What DLinear and NLinear share besides their linear layer.</summary>
internal static class LinearForecasting
{
    /// <summary>
    /// Forecasts every series of the windows <c>[batch, length, series]</c>, <c>[length, series]</c> or, for one series,
    /// <c>[batch, length]</c>. <paramref name="forecast"/> maps <c>[batch, series, length]</c> to <c>[batch, series, horizon]</c>.
    /// </summary>
    /// <returns>The forecast, laid out like the windows.</returns>
    internal static Tensor<T> EachSeries<T>(
        IEngine engine, string model, Tensor<T> input, int length, int horizon, int series, Func<Tensor<T>, Tensor<T>> forecast)
    {
        bool rows = input.Rank == 2 && series == 1 && input.Shape[1] == length;
        bool one = !rows && input.Rank == 2;
        int last = input.Rank - 1;
        if (!rows && (input.Rank is not (2 or 3) || input.Shape[last] != series || input.Shape[last - 1] != length))
            throw new ArgumentException(
                $"{model} takes [batch, {length}, {series}]: {length} steps of {series} series. It got " +
                $"[{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        int batch = one ? 1 : input.Shape[0];
        // One series needs no transposing: [batch, length, 1] and [batch, 1, length] hold the same values in the same order.
        var bySeries = series == 1
            ? engine.Reshape(input, new[] { batch, 1, length })
            : engine.TensorPermute(one ? engine.Reshape(input, new[] { 1, length, series }) : input, new[] { 0, 2, 1 });

        var output = forecast(bySeries);
        if (output.Rank != 3 || output.Shape[0] != batch || output.Shape[1] != series || output.Shape[2] != horizon)
            throw new InvalidOperationException(
                $"{model}'s layers must return [{batch}, {series}, {horizon}]; they returned [{string.Join(", ", output.Shape.ToArray())}].");

        if (rows) return engine.Reshape(output, new[] { batch, horizon });
        var byTime = series == 1
            ? engine.Reshape(output, new[] { batch, horizon, 1 })
            : engine.TensorPermute(output, new[] { 0, 2, 1 });
        return one ? engine.Reshape(byTime, new[] { horizon, series }) : byTime;
    }

    /// <summary>
    /// The matrix <c>[length, length]</c> that turns a window (a row) into its centred moving average, with the window's first and
    /// last value repeated beyond its ends.
    /// </summary>
    internal static Tensor<T> AveragingMatrix<T>(int length, int kernel)
    {
        int side = (kernel - 1) / 2;
        var counts = new double[length * length];
        for (int t = 0; t < length; t++)
            for (int j = t - side; j <= t + side; j++)
                counts[Math.Min(length - 1, Math.Max(0, j)) * length + t]++;
        for (int i = 0; i < counts.Length; i++) counts[i] /= kernel;
        return new Tensor<double>(counts, new[] { length, length }).Cast<T>();
    }
}
