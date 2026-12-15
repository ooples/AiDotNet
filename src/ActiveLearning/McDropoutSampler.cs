using AiDotNet.ActiveLearning.Strategies.Bayesian;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.UncertaintyQuantification.Layers;

namespace AiDotNet.ActiveLearning;

/// <summary>
/// Monte Carlo dropout forward passes for the Bayesian acquisition functions (BALD, BatchBALD, variation ratios),
/// following Gal and Ghahramani 2016 and Gal, Islam and Ghahramani 2017: every pass runs the input through the
/// network with its dropout layers sampling, so the spread of the passes reflects the model's epistemic uncertainty.
/// </summary>
/// <remarks>
/// Earlier versions perturbed the output logits of a deterministic <c>Predict</c>, so the scores measured the injected
/// noise, not the model. Now:
/// <list type="bullet">
/// <item>An <see cref="IDropoutModel{T, TInput, TOutput}"/> samples through <c>PredictWithDropout</c>.</item>
/// <item>A <see cref="NeuralNetworkBase{T}"/> with dropout layers runs its layers directly with the network in
/// inference mode (so normalization uses its running statistics) and only the dropout layers sampling.</item>
/// <item>Any other model is deterministic: every pass is the same prediction, so the mutual information and the
/// variation ratio are exactly 0 for every point. No noise is fabricated; a warning is traced instead.</item>
/// </list>
/// </remarks>
internal static class McDropoutSampler
{
    /// <summary>Runs <paramref name="passes"/> stochastic forward passes of <paramref name="model"/> on <paramref name="input"/>.</summary>
    public static List<Tensor<T>> Sample<T>(
        IFullModel<T, Tensor<T>, Tensor<T>> model, Tensor<T> input, int passes, double dropoutRate, string strategyName)
    {
        int count = Math.Max(1, passes);
        var samples = new List<Tensor<T>>(count);

        if (model is IDropoutModel<T, Tensor<T>, Tensor<T>> dropoutModel)
        {
            var rate = MathHelper.GetNumericOperations<T>().FromDouble(dropoutRate);
            dropoutModel.SetDropoutEnabled(true);
            try
            {
                for (int i = 0; i < count; i++)
                {
                    samples.Add(dropoutModel.PredictWithDropout(input, rate));
                }
            }
            finally
            {
                dropoutModel.SetDropoutEnabled(false);
            }

            return samples;
        }

        if (model is NeuralNetworkBase<T> network && TrySampleNetwork(network, input, count, samples))
        {
            return samples;
        }

        WarnDeterministic(strategyName);
        var prediction = model.Predict(input);
        for (int i = 0; i < count; i++)
        {
            samples.Add(prediction);
        }

        return samples;
    }

    /// <summary>
    /// Samples a network through its dropout layers; returns false (and leaves <paramref name="samples"/> empty) when
    /// the network has none.
    /// </summary>
    private static bool TrySampleNetwork<T>(NeuralNetworkBase<T> network, Tensor<T> input, int count, List<Tensor<T>> samples)
    {
        var layers = network.Layers;
        var dropoutLayers = new List<ILayer<T>>();
        foreach (var layer in layers)
        {
            if (layer is DropoutLayer<T> || layer is MCDropoutLayer<T>)
            {
                dropoutLayers.Add(layer);
            }
        }

        if (dropoutLayers.Count == 0)
        {
            return false;
        }

        bool wasTraining = network.IsTrainingMode;
        var monteCarloModes = new Dictionary<MCDropoutLayer<T>, bool>();
        network.SetTrainingMode(false);
        try
        {
            foreach (var layer in dropoutLayers)
            {
                if (layer is MCDropoutLayer<T> mc)
                {
                    monteCarloModes[mc] = mc.MonteCarloMode;
                    mc.MonteCarloMode = true;
                }
                else
                {
                    layer.SetTrainingMode(true);
                }
            }

            for (int i = 0; i < count; i++)
            {
                var current = input;
                foreach (var layer in layers)
                {
                    current = layer.Forward(current);
                }

                // A layer may hand back a buffer it reuses on the next pass, so keep a copy
                samples.Add(current.Clone());
            }
        }
        finally
        {
            foreach (var kvp in monteCarloModes)
            {
                kvp.Key.MonteCarloMode = kvp.Value;
            }

            foreach (var layer in dropoutLayers)
            {
                layer.SetTrainingMode(false);
            }

            network.SetTrainingMode(wasTraining);
        }

        return true;
    }

    internal static void WarnDeterministic(string strategyName)
    {
        System.Diagnostics.Trace.TraceWarning(
            $"{strategyName}: the model has no stochastic forward pass (no dropout layers and not an IDropoutModel), " +
            "so every Monte Carlo pass is identical and the score is 0 for every point. Use a network with dropout " +
            "layers (for example MCDropoutNeuralNetwork) for Bayesian active learning.");
    }
}
