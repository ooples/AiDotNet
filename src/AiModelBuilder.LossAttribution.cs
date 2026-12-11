using AiDotNet.Diagnostics;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    // Builds the loss-attribution report that ProfilingConfig.EnableLossAttribution / EnableWeightEntropyCalorimeter
    // ask for, from the trained model and the build's own training and validation predictions, and attaches it to the
    // result (and to its profiling report when one was captured). Runs from AttachDiagnostics, so every build path
    // that returns a trained model (in-memory and streaming) reports it.
    private void AttachLossAttribution(AiModelResult<T, TInput, TOutput> result)
    {
        if (_profilingConfig is not { Enabled: true } config
            || !(config.EnableLossAttribution || config.EnableWeightEntropyCalorimeter)
            || result.Model is not { } model)
        {
            return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var weightEntropies = new List<WeightEntropySummary>();
        var mantissaPrecisions = new List<MantissaPrecisionSummary>();
        if (config.EnableWeightEntropyCalorimeter)
        {
            double nominalBits = NominalBitsPerWeight();
            foreach (var (name, parameters) in ParameterGroups(model))
            {
                var values = new float[parameters.Length];
                numOps.ToFloatSpan(parameters.AsSpan(), values);
                weightEntropies.Add(LossAttributionAnalyzer.AnalyzeWeights(
                    name, values, nominalBitsPerWeight: nominalBits, numBins: config.WeightEntropyBins));
                mantissaPrecisions.Add(LossAttributionAnalyzer.AnalyzeMantissaPrecision(name, values));
            }
        }

        double validationNll = double.NaN;
        double? trainingNll = null;
        long evaluatedTokens = 0;
        if (config.EnableLossAttribution
            && IsNegativeLogLikelihood(model.DefaultLossFunction)
            && result.OptimizationResult is { } optimization)
        {
            if (TryMeanLoss(model.DefaultLossFunction, optimization.ValidationResult, numOps, out double validation, out long count))
            {
                validationNll = validation;
                evaluatedTokens = count;
            }
            if (TryMeanLoss(model.DefaultLossFunction, optimization.TrainingResult, numOps, out double training, out _))
                trainingNll = training;
        }

        var report = new LossAttributionReport
        {
            ModelName = model.GetType().Name,
            EvaluatedTokens = evaluatedTokens,
            ValidationNll = validationNll,
            TrainingNll = trainingNll,
            WeightEntropies = weightEntropies,
            MantissaPrecisions = mantissaPrecisions,
        };
        result.LossAttributionReport = report;
        if (result.ProfilingReport is { } profile)
            profile.LossAttribution = report;
    }

    // One group per parameterized layer for a neural network, otherwise the model's whole parameter vector.
    private static IEnumerable<(string Name, Vector<T> Parameters)> ParameterGroups(IFullModel<T, TInput, TOutput> model)
    {
        if (model is NeuralNetworkBase<T> network)
        {
            var layers = network.LayersReadOnly;
            for (int i = 0; i < layers.Count; i++)
            {
                if (layers[i].ParameterCount > 0)
                    yield return ($"{i}:{layers[i].GetType().Name}", layers[i].GetParameters());
            }
            yield break;
        }

        yield return (model.GetType().Name, model.GetParameters());
    }

    // Only these losses are a mean negative log-likelihood in nats, which is what ValidationNll and TrainingNll report.
    private static bool IsNegativeLogLikelihood(ILossFunction<T> loss) =>
        loss is CrossEntropyLoss<T>
            or CrossEntropyWithLogitsLoss<T>
            or CategoricalCrossEntropyLoss<T>
            or SparseCategoricalCrossEntropyLoss<T>
            or BinaryCrossEntropyLoss<T>
            or BinaryCrossEntropyWithLogitsLoss<T>;

    private static bool TryMeanLoss(
        ILossFunction<T> loss,
        OptimizationResult<T, TInput, TOutput>.DatasetResult? data,
        INumericOperations<T> numOps,
        out double meanLoss,
        out long count)
    {
        meanLoss = double.NaN;
        count = 0;
        if (data is null || data.Predictions is not { } predictions || data.Y is not { } targets)
            return false;
        Vector<T> predicted, actual;
        try
        {
            predicted = ConversionsHelper.ConvertToVector<T, TOutput>(predictions);
            actual = ConversionsHelper.ConvertToVector<T, TOutput>(targets);
        }
        catch (InvalidOperationException)
        {
            return false;
        }
        catch (ArgumentException)
        {
            return false;
        }
        if (predicted.Length == 0 || actual.Length == 0)
            return false;

        meanLoss = numOps.ToDouble(loss.CalculateLoss(predicted, actual));
        count = actual.Length;
        return true;
    }

    private static double NominalBitsPerWeight() =>
        typeof(T) == typeof(double) ? 64.0
        : typeof(T) == typeof(float) ? 32.0
#if NET5_0_OR_GREATER
        : typeof(T) == typeof(Half) ? 16.0
#endif
        : 32.0;
}
