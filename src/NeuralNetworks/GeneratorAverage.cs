using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks;

/// <summary>The moving average of a generator's weights and running statistics that GANs generate images with.</summary>
internal static class GeneratorAverage<T>
{
    /// <summary>A second network of the same architecture that starts as a copy of <paramref name="generator"/>.</summary>
    internal static NeuralNetworkBase<T> Create(NeuralNetworkArchitecture<T> architecture, NeuralNetworkBase<T> generator)
    {
        var average = new FeedForwardNeuralNetwork<T>(architecture, options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = 0.0 });
        Update(average, generator, 0.0);
        average.SetTrainingMode(false);
        return average;
    }

    /// <summary>average = decay * average + (1 - decay) * generator, for every weight and running statistic.</summary>
    internal static void Update(NeuralNetworkBase<T> average, NeuralNetworkBase<T> generator, double decay)
    {
        average.MaterializeParameters();
        generator.MaterializeParameters();
        var targets = Values(average);
        var sources = Values(generator);
        if (targets.Count != sources.Count)
            throw new InvalidOperationException(
                $"The averaged generator holds {targets.Count} tensors and the generator {sources.Count}; they must have the same layers.");

        var engine = AiDotNetEngine.Current;
        var numbers = MathHelper.GetNumericOperations<T>();
        T kept = numbers.FromDouble(decay), added = numbers.FromDouble(1.0 - decay);
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        for (int i = 0; i < targets.Count; i++)
        {
            AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(engine, targets[i], sources[i], kept, added);
            targets[i].IncrementVersion();
            engine.InvalidatePersistentTensor(targets[i]);
        }
    }

    private static List<Tensor<T>> Values(NeuralNetworkBase<T> network)
    {
        var values = new List<Tensor<T>>(TapeTrainingStep<T>.CollectParameters(network.Layers, structureVersion: -1));
        values.AddRange(network.CollectRegisteredBuffers());
        return values;
    }
}
