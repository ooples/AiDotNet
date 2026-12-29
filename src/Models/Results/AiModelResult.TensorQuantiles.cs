using AiDotNet.Finance.Base;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;

namespace AiDotNet.Models.Results;

public partial class AiModelResult<T, TInput, TOutput>
{
    private Matrix<T> ForecastTensorQuantiles(
        IAnalyticQuantileForecaster<T> model, Vector<T> history, int steps,
        double[]? quantiles, ForecastSamplingOptions? sampling, Matrix<T>? exogenousVariables)
    {
        if (history.Length < model.SequenceLength)
            throw new ArgumentException($"The model requires at least {model.SequenceLength} observations.", nameof(history));
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), steps, "Forecast at least one step.");
        if (exogenousVariables is not null)
            throw new NotSupportedException("This univariate model does not accept exogenous variables.");

        var requested = quantiles ?? model.NativeQuantiles.ToArray();
        foreach (var level in requested)
            if (!(level > 0 && level < 1))
                throw new ArgumentOutOfRangeException(nameof(quantiles), level, "Quantile levels must lie strictly between zero and one.");
        sampling ??= new ForecastSamplingOptions();
        sampling.Validate();
        if (requested.Length == 0) return new Matrix<T>(steps, 0);

        using var runtime = Configuration.CompilationRuntimeSettings.Push(
            CompilationOptions, JitCompilationConfig, configureBackendRuntime: true);
        var initial = history.ToArray();
        if (steps <= model.PredictionHorizon)
        {
            var direct = ForecastWindow(initial, requested);
            return ResultEngine.TensorNarrow(direct, 0, 0, steps).Contiguous().ToMatrix();
        }

        // The path sampler used by the series view needs ordered, distinct levels
        // for interpolation. Map its output back to the caller's order.
        var levels = requested.Concat(model.NativeQuantiles).Distinct().OrderBy(level => level).ToArray();
        var columns = Array.ConvertAll(requested, level => Array.IndexOf(levels, level));
        var own = ToRows(ForecastWindow(initial, levels), model.PredictionHorizon);
        var forecasts = ForecastPathSampler.Forecast(own, levels, columns, steps, sampling, drawn =>
        {
            var paths = new double[drawn.Length][];
            for (int i = 0; i < drawn.Length; i++)
            {
                // Slide the entire supplied history, including available lag prefixes.
                int generated = Math.Min(initial.Length, drawn[i].Length);
                int kept = initial.Length - generated;
                var window = new T[initial.Length];
                Array.Copy(initial, generated, window, 0, kept);
                var tail = drawn[i].Span.Slice(drawn[i].Length - generated);
                ArimaEstimation.ToVector<T>(tail.ToArray()).AsSpan().CopyTo(window.AsSpan(kept));
                paths[i] = ToRows(ForecastWindow(window, levels), 1)[0];
            }
            return paths;
        });
        var data = ArimaEstimation.ToVector<T>(forecasts.SelectMany(row => row).ToArray());
        return new Tensor<T>(new[] { steps, columns.Length }, data).ToMatrix();

        double[][] ToRows(Tensor<T> block, int count)
        {
            var values = ArimaEstimation.ToDoubles(ResultEngine.TensorNarrow(block, 0, 0, count).Contiguous().ToVector());
            var rows = new double[count][];
            for (int i = 0; i < count; i++)
                rows[i] = values.AsSpan(i * levels.Length, levels.Length).ToArray();
            return rows;
        }

        Tensor<T> ForecastWindow(T[] values, double[] query)
        {
            var window = new Tensor<T>(new[] { 1, values.Length, 1 }, new Vector<T>(values));
            if (window is not TInput input)
                throw new InvalidOperationException("Tensor forecast input expected.");
            if (PreprocessingInfo?.IsFitted == true)
                input = PreprocessingInfo.TransformFeatures(input);
            var prepared = ApplySelectedFeaturesForPrediction(input);
            if (prepared is not Tensor<T> features)
                throw new InvalidOperationException("Tensor forecast features expected.");

            int horizon = model.PredictionHorizon;
            // The compiled point graph can have a different accumulation order
            // from the native head. Anchor every level to the same location as
            // Predict, then use the native scale and degrees of freedom.
            if (DispatchModelInference(prepared) is not Tensor<T> location || location.Length != horizon)
                throw new InvalidOperationException("Expected a point forecast for each step of the horizon.");
            var distribution = model.ForecastAtLocation(features, location, query);
            if (distribution.Rank != 2 || distribution.Shape[0] != horizon || distribution.Shape[1] != query.Length)
                throw new InvalidOperationException("Expected one row per forecast step and one column per quantile.");
            if (PreprocessingInfo?.IsTargetFitted != true) return distribution;

            // Apply inverse target transforms to complete horizons, as in Predict.
            var restored = new Tensor<T>[query.Length];
            for (int j = 0; j < query.Length; j++)
            {
                var forecast = ResultEngine.TensorSliceAxis(distribution, 1, j).Reshape(new[] { 1, horizon });
                if (forecast is not TOutput target ||
                    PreprocessingInfo.InverseTransformPredictions(target) is not Tensor<T> original ||
                    original.Length != horizon)
                    throw new InvalidOperationException("The inverse target transformation changed the forecast horizon.");
                restored[j] = original.Reshape(new[] { horizon });
            }
            return ResultEngine.TensorStack(restored, 1);
        }
    }
}
