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
            foreach (var (name, parameters, weightMatrix) in ParameterGroups(model))
            {
                var values = new float[parameters.Length];
                numOps.ToFloatSpan(parameters.AsSpan(), values);
                // Redundancy is measured between rows of the layer's weight matrix alone (no biases); a group without
                // one reports it as not measured.
                int rows = 0, cols = 0;
                float[] matrix = Array.Empty<float>();
                if (weightMatrix is { Rank: >= 2, Length: > 0 } weights && weights.Shape[0] >= 2)
                {
                    rows = weights.Shape[0];
                    cols = weights.Length / rows;
                    var weightValues = weights.ToArray();
                    matrix = new float[weightValues.Length];
                    numOps.ToFloatSpan(weightValues, matrix);
                }
                weightEntropies.Add(LossAttributionAnalyzer.AnalyzeWeights(
                    name, values, rows: rows, cols: cols, nominalBitsPerWeight: nominalBits,
                    numBins: config.WeightEntropyBins, matrix: matrix));
                mantissaPrecisions.Add(LossAttributionAnalyzer.AnalyzeMantissaPrecision(name, values));
            }
        }

        double validationNll = double.NaN;
        double? trainingNll = null;
        long evaluatedTokens = 0;
        if (config.EnableLossAttribution
            && NegativeLogLikelihoodKindOf(model.DefaultLossFunction) is { } kind
            && result.OptimizationResult is { } optimization)
        {
            if (TryMeanLoss(kind, optimization.ValidationResult, numOps, out double validation, out long count))
            {
                validationNll = validation;
                evaluatedTokens = count;
            }
            if (TryMeanLoss(kind, optimization.TrainingResult, numOps, out double training, out _))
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

    // One group per parameterized layer for a neural network (with the layer's weight matrix, when it has one),
    // otherwise the model's whole parameter vector.
    private static IEnumerable<(string Name, Vector<T> Parameters, Tensor<T>? WeightMatrix)> ParameterGroups(
        IFullModel<T, TInput, TOutput> model)
    {
        if (model is NeuralNetworkBase<T> network)
        {
            var layers = network.LayersReadOnly;
            for (int i = 0; i < layers.Count; i++)
            {
                if (layers[i].ParameterCount > 0)
                    yield return ($"{i}:{layers[i].GetType().Name}", layers[i].GetParameters(), layers[i].GetWeights());
            }
            yield break;
        }

        yield return (model.GetType().Name, model.GetParameters(), null);
    }

    // The losses whose value is a negative log-likelihood, and how their predictions and targets are laid out.
    private static NegativeLogLikelihoodKind? NegativeLogLikelihoodKindOf(ILossFunction<T> loss) => loss switch
    {
        SparseCategoricalCrossEntropyLoss<T> => NegativeLogLikelihoodKind.SparseCategorical,
        CrossEntropyWithLogitsLoss<T> => NegativeLogLikelihoodKind.CategoricalLogits,
        CrossEntropyLoss<T> or CategoricalCrossEntropyLoss<T> => NegativeLogLikelihoodKind.Categorical,
        BinaryCrossEntropyWithLogitsLoss<T> => NegativeLogLikelihoodKind.BinaryLogits,
        BinaryCrossEntropyLoss<T> => NegativeLogLikelihoodKind.Binary,
        _ => null,
    };

    // The mean NLL per row (one row per sample or token, the class axis last) or per element for binary losses. The
    // loss's own CalculateLoss is not used: on flattened vectors it sums over rows and classes, normalizes logits across
    // rows and reads every sparse label from the first row; and a model trained on logits may predict probabilities.
    private static bool TryMeanLoss(
        NegativeLogLikelihoodKind kind,
        OptimizationResult<T, TInput, TOutput>.DatasetResult? data,
        INumericOperations<T> numOps,
        out double meanLoss,
        out long count)
    {
        meanLoss = double.NaN;
        count = 0;
        if (data is null || data.Predictions is not { } predictions || data.Y is not { } targets)
            return false;
        if (!TryFlatten(predictions, numOps, out var predicted, out int classes)
            || !TryFlatten(targets, numOps, out var actual, out _))
        {
            return false;
        }

        return LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(kind, predicted, classes, actual, out meanLoss, out count);
    }

    // The values of a prediction or target in row-major order, with the size of its last (class) axis.
    [AiDotNet.Attributes.ScalarKernel("Copies each prediction and target value once into the double buffer the report's NLL is computed from.")]
    private static bool TryFlatten(TOutput value, INumericOperations<T> numOps, out double[] values, out int lastAxis)
    {
        switch (value)
        {
            case Tensor<T> tensor:
            {
                var data = tensor.ToArray();
                values = new double[data.Length];
                for (int i = 0; i < data.Length; i++)
                    values[i] = numOps.ToDouble(data[i]);
                lastAxis = tensor.Rank >= 2 ? tensor.Shape[tensor.Rank - 1] : 1;
                break;
            }
            case Matrix<T> matrix:
            {
                values = new double[matrix.Rows * matrix.Columns];
                for (int r = 0; r < matrix.Rows; r++)
                {
                    for (int c = 0; c < matrix.Columns; c++)
                        values[r * matrix.Columns + c] = numOps.ToDouble(matrix[r, c]);
                }
                lastAxis = matrix.Columns;
                break;
            }
            default:
            {
                Vector<T> flat;
                try
                {
                    flat = ConversionsHelper.ConvertToVector<T, TOutput>(value);
                }
                catch (Exception ex) when (ex is InvalidOperationException or ArgumentException)
                {
                    values = Array.Empty<double>();
                    lastAxis = 0;
                    return false;
                }
                values = new double[flat.Length];
                for (int i = 0; i < values.Length; i++)
                    values[i] = numOps.ToDouble(flat[i]);
                lastAxis = 1;
                break;
            }
        }

        return values.Length > 0;
    }

    private static double NominalBitsPerWeight() =>
        typeof(T) == typeof(double) ? 64.0
        : typeof(T) == typeof(float) ? 32.0
#if NET5_0_OR_GREATER
        : typeof(T) == typeof(Half) ? 16.0
#endif
        : 32.0;
}
