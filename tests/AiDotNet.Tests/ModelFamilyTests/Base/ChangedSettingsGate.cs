using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Changes a value the training step reads between two steps, compiled and uncompiled.
/// </summary>
/// <remarks>
/// <para>
/// A compiled step once kept the first auxiliary loss weight for good, so a schedule on it did nothing and no error said so.
/// Here the same network trains from the same weights with and without compilation. After the change both must still agree,
/// and the change must show in the weights.
/// </para>
/// <para>
/// Changed are the learning rate of the network's optimizer and the network's own settable loss weights, temperatures,
/// betas and rates, and those of its layers. A layer's auxiliary weight counts only where the network switched that loss
/// on. A dropout rate is fixed when its layer is built, so nothing can change it between two steps.
/// </para>
/// </remarks>
internal static class ChangedSettingsGate
{
    private const int StepsBefore = 4;
    private const int StepsAfter = 4;

    // Each network trains four times and twice more per setting; above this size that does not fit the lane.
    internal const long MaximumParameters = 20_000_000;

    private const string LearningRate = "LearningRate";

    private static readonly Regex TrainingValue = new(
        "(?:Weight|Temperature|Beta|Rate|Coefficient|Lambda|Alpha|Gamma)$", RegexOptions.CultureInvariant);

    /// <summary>Checks every changeable setting of a network.</summary>
    /// <param name="fixture">The concrete test class.</param>
    /// <param name="testMethod">The calling test.</param>
    /// <param name="create">Builds the network with its layers sized, always the same one.</param>
    /// <param name="step">One training step on the fixture's batch.</param>
    /// <returns>What was recorded for each setting.</returns>
    internal static IReadOnlyDictionary<string, string> CheckNetwork<T>(Type fixture, string testMethod, Func<NeuralNetworkBase<T>> create, Action<NeuralNetworkBase<T>> step)
    {
        var outcomes = new Dictionary<string, string>(StringComparer.Ordinal);
        string model;
        List<PropertyInfo> properties;
        List<string> layerValues;
        List<double[]> start;
        using (var sample = create())
        {
            model = PaperFidelityResultLog.ModelKey(sample.GetType());
            if (sample.ParameterCount > MaximumParameters)
            {
                PaperFidelityResultLog.Record(PaperFidelityCheck.ChangedSettings, fixture, model, "All", "NotMeasured",
                    $"{sample.ParameterCount} parameters, more than {MaximumParameters}", testMethod);
                outcomes["All"] = "NotMeasured";
                return outcomes;
            }

            properties = Changeable<T>(sample.GetType())
                .Where(p => p.DeclaringType != typeof(NeuralNetworkBase<T>) && InUseOnNetwork(sample, p))
                .ToList();
            layerValues = AllLayers(sample).SelectMany(layer => InUse<T>(layer).Select(p => LayerValue(layer, p)))
                .Distinct(StringComparer.Ordinal).OrderBy(name => name, StringComparer.Ordinal).ToList();
            start = Weights(sample);
        }

        double tolerance = typeof(T) == typeof(double) ? 1e-6 : 1e-2;
        var failures = new Dictionary<string, string>(StringComparer.Ordinal);
        var measured = new HashSet<string>(StringComparer.Ordinal);
        string precision = typeof(T).Name;
        // Why a step that was to run compiled did not, during the current check.
        string? uncompiledReason = null;

        List<double[]> Train(bool compile, Action<NeuralNetworkBase<T>>? change, bool perturb = false)
        {
            using var network = create();
            network.SetTrainingMode(true);
            var saved = TensorCodecOptions.Current;
            try
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                CompiledTapeTrainingStep<T>.Invalidate(network);
                if (perturb) MoveByOneRoundingUnit(network);
                for (int i = 0; i < StepsBefore; i++) step(network);
                change?.Invoke(network);
                var log = EagerTrainingLog.Collect();
                for (int i = 0; i < StepsAfter; i++) step(network);
                if (compile && (log.StepCount > 0 || !log.AnyGradient))
                    uncompiledReason ??= log.Reason ?? "the training step does not say that it ran";
                return Weights(network);
            }
            finally
            {
                TensorCodecOptions.SetCurrent(saved);
                CompiledTapeTrainingStep<T>.Invalidate(network);
            }
        }

        void Report(string setting, Func<string?> check)
        {
            string name = precision + "." + setting;
            uncompiledReason = null;
            string? failure;
            try { failure = check(); }
            // Any exception is this setting's result; the test reports it by name.
            catch (Exception error) { failure = $"{error.GetType().Name}: {error.Message}"; }
            if (failure is not null) failures[name] = failure;
            // Two uncompiled runs agree whatever a compiled step would do.
            string? notMeasured = failure is null && uncompiledReason is { } reason ? "the step did not run compiled: " + reason : null;
            if (notMeasured is null) measured.Add(name);
            outcomes[name] = failure is not null ? "Failed" : notMeasured is not null ? "NotMeasured" : "Matches";
            PaperFidelityResultLog.Record(PaperFidelityCheck.ChangedSettings, fixture, model, name, outcomes[name], failure ?? notMeasured, testMethod);
        }

        List<double[]>? unchanged = null, unchangedCompiled = null;
        // How far the uncompiled steps themselves move when every starting weight is off by one rounding unit: a compiled
        // step that adds or reduces in another order is off by about that much after its first operation. A model whose
        // training amplifies rounding (Adam normalizing the rounding noise of a gradient that is exactly zero, such as that
        // of a bias in front of instance normalization) ends that far apart whichever way it is computed. Measured once,
        // and only when the plain comparison fails.
        double? roundingDrift = null;
        double RoundingDrift()
        {
            if (roundingDrift is { } known) return known;
            if (unchanged is not { } reference) return 0;
            double drift = Distance(reference, Train(compile: false, change: null, perturb: true));
            roundingDrift = drift;
            return drift;
        }

        string? Compare(List<double[]> uncompiled, List<double[]> compiled)
        {
            var failure = Disagreement(start, uncompiled, compiled, tolerance);
            if (failure is null) return null;
            double gap = Distance(uncompiled, compiled), drift = RoundingDrift();
            return gap <= RoundingAmplification * drift ? null
                : failure + string.Format(CultureInfo.InvariantCulture,
                    "; starting weights one rounding unit apart end only {0:E2} apart uncompiled", drift);
        }

        Report("Unchanged", () =>
        {
            unchanged = Train(compile: false, change: null);
            unchangedCompiled = Train(compile: true, change: null);
            return Compare(unchanged, unchangedCompiled);
        });

        if (unchanged is { } reference && unchangedCompiled is { } compiledReference)
        {
            // Compiled and uncompiled may already differ without a change, for example when they draw random numbers in
            // another order. Then the change must at least have an effect in both.
            bool comparable = failures.Count == 0;
            Check(LearningRate, network =>
            {
                if (network.ResolveTrainingOptimizer() is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer)
                    throw new NotSupportedException("the network's optimizer has no learning rate to change");
                optimizer.SetScheduledLearningRate(optimizer.GetCurrentLearningRate() * 0.5);
            });
            foreach (var property in properties)
            {
                Check(property.Name, network => Halve(property, network));
            }

            foreach (string name in layerValues)
            {
                Check(name, network =>
                {
                    foreach (var layer in AllLayers(network))
                        foreach (var property in InUse<T>(layer).Where(p => LayerValue(layer, p) == name))
                            Halve(property, layer);
                });
            }

            void Check(string setting, Action<NeuralNetworkBase<T>> change) => Report(setting, () =>
            {
                var uncompiled = Train(compile: false, change);
                if (Distance(reference, uncompiled) == 0) return "changing it does not change the training step";
                var compiled = Train(compile: true, change);
                if (Distance(compiledReference, compiled) == 0) return "changing it does not reach the compiled training step";
                return comparable ? Compare(uncompiled, compiled) : null;
            });
        }

        ModelGateRecords.Enforce(ModelGateRecords.ChangedSettingsGate, model, failures, measured.Contains);
        return outcomes;
    }

    /// <summary>
    /// How much further than the rounding control (<see cref="MoveByOneRoundingUnit{T}"/>) a compiled step may end from the
    /// uncompiled one. The two differ by rounding at many operations of every step, the control by one unit once, so they
    /// agree in order of magnitude, not exactly; a step that leaves out or repeats part of the update ends much further.
    /// </summary>
    private const double RoundingAmplification = 4;

    /// <summary>
    /// Moves every weight by one unit in the last place of its type, up or down at random (a fixed seed), before training:
    /// the size of the difference one operation in another order makes.
    /// </summary>
    private static void MoveByOneRoundingUnit<T>(NeuralNetworkBase<T> network)
    {
        double unit = typeof(T) == typeof(float) ? Math.Pow(2, -23) : Math.Pow(2, -52);
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var weights = network.GetParameters();
        var random = new Random(17);
        for (int i = 0; i < weights.Length; i++)
        {
            double value = ops.ToDouble(weights[i]);
            weights[i] = ops.FromDouble(value * (1 + (random.Next(2) == 0 ? -unit : unit)));
        }

        network.SetParameters(weights);
    }

    private static IEnumerable<PropertyInfo> Changeable<T>(Type type) => type.GetProperties(BindingFlags.Instance | BindingFlags.Public)
        .Where(p => p.GetMethod is { IsPublic: true } && p.SetMethod is { IsPublic: true } && p.GetIndexParameters().Length == 0
            && (p.PropertyType == typeof(T) || p.PropertyType == typeof(double) || p.PropertyType == typeof(float))
            && TrainingValue.IsMatch(p.Name))
        .GroupBy(p => p.Name, StringComparer.Ordinal).Select(g => g.First());

    /// <summary>The changeable values of a layer, without the weight of a loss that is switched off.</summary>
    private static IEnumerable<PropertyInfo> InUse<T>(ILayer<T> layer)
    {
        bool lossIsOff = layer.GetType().GetProperty("UseAuxiliaryLoss")?.GetValue(layer) is false;
        return lossIsOff ? Enumerable.Empty<PropertyInfo>() : Changeable<T>(layer.GetType());
    }

    /// <summary>Whether a network-level loss weight scales an active term in the current configuration.</summary>
    private static bool InUseOnNetwork<T>(NeuralNetworkBase<T> network, PropertyInfo property)
    {
        if (network is GenerativeAdversarialNetwork<T> gan)
        {
            if (property.Name == nameof(GenerativeAdversarialNetwork<T>.FeatureMatchingWeight) && !gan.MatchesFeatures)
                return false;
            if (property.Name == nameof(GenerativeAdversarialNetwork<T>.AuxiliaryLossWeight) && !gan.HasAuxiliaryTerm)
                return false;
        }

        return true;
    }

    private static string LayerValue<T>(ILayer<T> layer, PropertyInfo property) => layer.GetType().Name.Split('`')[0] + "." + property.Name;

    private static List<ILayer<T>> AllLayers<T>(NeuralNetworkBase<T> network)
    {
        var found = new List<ILayer<T>>();
        var seen = new HashSet<object>();
        var open = new Queue<ILayer<T>>(network.Layers);
        while (open.Count > 0)
        {
            var layer = open.Dequeue();
            if (!seen.Add(layer)) continue;
            found.Add(layer);
            foreach (var child in layer.GetSubLayers()) open.Enqueue(child);
        }

        return found;
    }

    private static void Halve(PropertyInfo property, object owner)
    {
        double value = Convert.ToDouble(property.GetValue(owner), CultureInfo.InvariantCulture);
        property.SetValue(owner, Convert.ChangeType(value == 0 ? 0.5 : value * 0.5, property.PropertyType, CultureInfo.InvariantCulture));
    }

    private static List<double[]> Weights<T>(NeuralNetworkBase<T> network) => network.GetParameterChunks()
        .Select(chunk => chunk.ToArray().Select(value => Convert.ToDouble(value, CultureInfo.InvariantCulture)).ToArray()).ToList();

    private static string? Disagreement(List<double[]> start, List<double[]> uncompiled, List<double[]> compiled, double tolerance)
    {
        double update = Distance(start, uncompiled);
        if (update == 0) return "training changed no weight";
        double gap = Distance(uncompiled, compiled);
        return gap <= tolerance * update ? null
            : string.Format(CultureInfo.InvariantCulture,
                "the compiled step ends {0:E2} away from the uncompiled one, {1:E2} of the whole update", gap, gap / update);
    }

    /// <summary>
    /// The Euclidean distance between two sets of weights. Weights that cannot be compared throw, so that the setting fails:
    /// an infinite distance would read as "the change has an effect".
    /// </summary>
    private static double Distance(List<double[]> first, List<double[]> second)
    {
        if (first.Count != second.Count)
            throw new InvalidOperationException($"the weights are in {first.Count} parts in one run and in {second.Count} in the other");
        double sum = 0;
        for (int chunk = 0; chunk < first.Count; chunk++)
        {
            if (first[chunk].Length != second[chunk].Length)
                throw new InvalidOperationException($"part {chunk} has {first[chunk].Length} weights in one run and {second[chunk].Length} in the other");
            for (int i = 0; i < first[chunk].Length; i++)
            {
                double gap = first[chunk][i] - second[chunk][i];
                sum += gap * gap;
            }
        }

        if (double.IsNaN(sum) || double.IsInfinity(sum)) throw new InvalidOperationException("the weights are not finite after training");
        return Math.Sqrt(sum);
    }
}
