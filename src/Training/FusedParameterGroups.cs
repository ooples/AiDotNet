using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using OptimizerType = AiDotNet.Tensors.Engines.Compilation.OptimizerType;

namespace AiDotNet.Training;

/// <summary>
/// The parameter groups of a compiled plan's optimizer: which group each parameter is in, and each group's learning-rate
/// factor and weight decay (PyTorch's <c>param_groups</c>).
/// </summary>
internal sealed class FusedParameterGroups
{
    internal FusedParameterGroups(int[] assignments, double[] rateFactors, double[] weightDecays)
    {
        Assignments = assignments;
        RateFactors = rateFactors;
        WeightDecays = weightDecays;
    }

    /// <summary>The group of each parameter, in the plan's parameter order.</summary>
    internal int[] Assignments { get; }

    /// <summary>What multiplies the scheduled learning rate, by group.</summary>
    internal double[] RateFactors { get; }

    /// <summary>The weight decay, by group.</summary>
    internal double[] WeightDecays { get; }

    /// <summary>
    /// Whether two configurations group the parameters and decay them alike. The rate factors may differ: a plan reads the
    /// groups' rates on every step, so a changed factor does not restart its moments.
    /// </summary>
    internal static bool SamePartition(FusedParameterGroups? left, FusedParameterGroups? right)
        => left is null || right is null
            ? left is null && right is null
            : left.Assignments.SequenceEqual(right.Assignments) && left.WeightDecays.SequenceEqual(right.WeightDecays);

    /// <summary>Whether <paramref name="type"/> keeps one state over all parameters, so it cannot run in groups.</summary>
    internal static bool KeepsGlobalState(OptimizerType type)
        => type is OptimizerType.HypergradientSGD or OptimizerType.DAdaptationSGD or OptimizerType.ScheduleFreeSGD
            or OptimizerType.LBFGS or OptimizerType.TrustRegion or OptimizerType.ConjugateGradient;

    /// <summary>Whether the plan's weight decay of <paramref name="type"/> is an L2 term added to the gradient.</summary>
    internal static bool DecaysThroughGradient(OptimizerType type, FusedOptimizerExtras? extras)
        => type is OptimizerType.SGD or OptimizerType.SGDMomentum or OptimizerType.Adam or OptimizerType.Nadam
                or OptimizerType.RAdam or OptimizerType.RMSprop or OptimizerType.Adagrad or OptimizerType.AdaMax
                or OptimizerType.AdaDelta
            || (type == OptimizerType.AMSGrad && extras?.DecoupledWeightDecay != true);
}

/// <summary>
/// What decides a step's <see cref="FusedParameterGroups"/>: the optimizer's layer-wise learning-rate decay and weight-decay
/// exemptions, and the rates the network's layers declare.
/// </summary>
internal sealed class FusedParameterGroupPolicy<T>
{
    private readonly GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly NeuralNetworkBase<T>? _network;

    /// <summary>All policy inputs shared by compiled and distributed group caches.</summary>
    internal readonly record struct CacheKey(
        double RateDecay, bool ExemptsVectors, bool GradientDecay, double WeightDecay, long LayerRateEpoch, int MaskSignature);

    private FusedParameterGroupPolicy(
        GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer, NeuralNetworkBase<T>? network,
        CacheKey key)
    {
        _optimizer = optimizer;
        _network = network;
        Key = key;
    }

    /// <summary>
    /// Equal keys on an unchanged parameter set give equal groups, so a steady-state step does not walk the layers again.
    /// </summary>
    internal CacheKey Key { get; }

    /// <summary>The policy of a step, or null when every parameter trains alike.</summary>
    /// <param name="optimizer">The step's optimizer.</param>
    /// <param name="network">The network that is stepping, or null when the owner is not one.</param>
    /// <param name="weightDecay">The weight decay of the parameters that take it.</param>
    /// <param name="gradientDecay">Whether that decay replaces the optimizer's L2 term, which spares the model's own
    /// exclusions as well.</param>
    internal static FusedParameterGroupPolicy<T>? Create(
        object optimizer, NeuralNetworkBase<T>? network, double weightDecay, bool gradientDecay)
    {
        if (optimizer is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> source) return null;
        double decay = source.LayerwiseLearningRateDecay;
        bool exemptsVectors = source.ExcludesBiasAndNormFromWeightDecay && (gradientDecay || weightDecay != 0.0);
        long epoch = network is null ? 0 : NeuralNetworks.Layers.LayerBase<T>.LearningRatePolicyEpoch;
        int maskSignature = optimizer is Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>> { HasTensorUniformMasks: true } maskedAdamW
            ? maskedAdamW.MaskPolicySignature
            : 0;
        return decay == 1.0 && !gradientDecay && !exemptsVectors && epoch == 0 && maskSignature == 0
            ? null
            : new FusedParameterGroupPolicy<T>(source, network,
                new CacheKey(decay, exemptsVectors, gradientDecay, weightDecay, epoch, maskSignature));
    }

    /// <summary>The factor of every parameter that does not train at the optimizer's own rate, or null when all do.</summary>
    internal Dictionary<Tensor<T>, double>? RateFactors()
    {
        var factors = _optimizer.LayerwiseRateFactors(_network);
        _network?.IncludeLayerLearningRateScales(ref factors);
        if (_optimizer is Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>> adamW
            && adamW.TryGetTensorUniformMasks(out var maskRates, out _)
            && maskRates is { Count: > 0 })
        {
            if (factors is null)
            {
                factors = maskRates;
            }
            else
            {
                foreach (var entry in maskRates)
                    factors[entry.Key] = factors.TryGetValue(entry.Key, out double existing) ? existing * entry.Value : entry.Value;
            }
        }
        return factors;
    }

    /// <summary>The groups of <paramref name="parameters"/>, or null when all of them train alike.</summary>
    internal FusedParameterGroups? Resolve(IReadOnlyList<Tensor<T>> parameters)
    {
        var factors = RateFactors();
        Dictionary<Tensor<T>, double>? maskRates = null;
        Dictionary<Tensor<T>, double>? maskDecays = null;
        if (_optimizer is Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>> adamW)
        {
            adamW.TryGetTensorUniformMasks(out maskRates, out maskDecays);
            if (maskRates is not null || maskDecays is not null)
            {
                for (int i = 0; i < parameters.Count; i++)
                {
                    var stepped = parameters[i];
                    if (stepped.Length <= 0)
                        continue;
                    if ((maskRates is not null && !maskRates.ContainsKey(stepped))
                        || (maskDecays is not null && !maskDecays.ContainsKey(stepped)))
                    {
                        throw new InvalidOperationException(
                            "AdamW mask configuration omits a stepped parameter tensor from MaskParameters.");
                    }
                }
            }
        }
        // Ask the network for its own exclusions only. Re-reading the optimizer's live
        // vector exemption here could give this key the policy of a later step.
        var excluded = Key.GradientDecay || Key.ExemptsVectors ? _network?.DecayExcludedParameters(_optimizer, exemptVectors: false) : null;
        var groups = new Dictionary<(double Factor, double Decay), int>();
        var assignments = new int[parameters.Count];
        bool uniform = true;
        for (int i = 0; i < parameters.Count; i++)
        {
            var parameter = parameters[i];
            double factor = factors is not null && factors.TryGetValue(parameter, out double own) ? own : 1.0;
            bool exempt = (Key.ExemptsVectors && parameter.Rank <= 1) || excluded?.Contains(parameter) == true;
            double decayFactor = maskDecays is not null && maskDecays.TryGetValue(parameter, out double maskDecay) ? maskDecay : 1.0;
            double effectiveDecay = exempt ? 0.0 : Key.WeightDecay * decayFactor;
            var key = (factor, effectiveDecay);
            if (!groups.TryGetValue(key, out int group)) groups[key] = group = groups.Count;
            assignments[i] = group;
            uniform &= factor == 1.0 && !exempt && decayFactor == 1.0;
        }

        // The groups alone carry a decay that replaces the L2 term, so without exempt parameters one is still needed.
        if (uniform && !Key.GradientDecay) return null;
        var rates = new double[groups.Count];
        var decays = new double[groups.Count];
        foreach (var entry in groups)
        {
            rates[entry.Value] = entry.Key.Factor;
            decays[entry.Value] = entry.Key.Decay;
        }

        return new FusedParameterGroups(assignments, rates, decays);
    }
}
