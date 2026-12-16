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
/// <item>A <see cref="NeuralNetworkBase{T}"/> with dropout layers (nested ones included) runs its own forward graph,
/// detached, with the network in inference mode (so normalization uses its running statistics) and only the dropout
/// layers sampling. An MC dropout network samples through its own sampler, which keeps its encoder deterministic.</item>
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
    /// Samples a network through its dropout layers, including those nested inside composite layers (a transformer
    /// block's own dropout, for example); returns false (and leaves <paramref name="samples"/> empty) when the network
    /// has none. Each pass runs the network's own training forward graph (so models whose forward does more than chain
    /// their layers, such as a vision transformer, keep their patch, position and class-token steps), detached and
    /// without gradients, with the network in inference mode and only the dropout layers sampling. Normalization
    /// statistics the forward would update are restored after each pass.
    /// </summary>
    private static bool TrySampleNetwork<T>(NeuralNetworkBase<T> network, Tensor<T> input, int count, List<Tensor<T>> samples)
    {
        if (network is UncertaintyQuantification.BayesianNeuralNetworks.MCDropoutNeuralNetwork<T> mcNetwork)
        {
            // The network owns which of its dropout layers sample: its encoder stays deterministic.
            samples.AddRange(mcNetwork.SamplePredictions(input, count));
            return true;
        }

        var dropoutLayers = new List<ILayer<T>>();
        var visited = new HashSet<ILayer<T>>();
        foreach (var layer in network.Layers)
        {
            CollectDropoutLayers(layer, dropoutLayers, visited);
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
                samples.Add(network.ForwardForTrainingDetached(input));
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

    /// <summary>Collects the dropout layers of <paramref name="layer"/>, searching composite layers' sublayers.</summary>
    internal static void CollectDropoutLayers<T>(ILayer<T> layer, List<ILayer<T>> found, HashSet<ILayer<T>> visited)
    {
        if (!visited.Add(layer))
        {
            return;
        }

        if (layer is DropoutLayer<T> || layer is MCDropoutLayer<T>)
        {
            found.Add(layer);
            return;
        }

        foreach (var sub in layer.GetSubLayers())
        {
            if (sub is not null)
            {
                CollectDropoutLayers(sub, found, visited);
            }
        }
    }

    internal static void WarnDeterministic(string strategyName)
    {
        System.Diagnostics.Trace.TraceWarning(
            $"{strategyName}: the model has no stochastic forward pass (no dropout layers and not an IDropoutModel), " +
            "so every Monte Carlo pass is identical and the score is 0 for every point. Use a network with dropout " +
            "layers (for example MCDropoutNeuralNetwork) for Bayesian active learning.");
    }
}
