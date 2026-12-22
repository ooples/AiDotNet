using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// A graph network that the builder trains on graphs: each step brings its own nodes, connections and labels.
/// </summary>
/// <typeparam name="T">The numeric type of the network.</typeparam>
internal interface IGraphTrainable<T> : IOwnTrainingSetup<T>
{
    /// <summary>The graph set by the caller, or null.</summary>
    Tensor<T>? ConfiguredTrainingGraph { get; }

    /// <summary>The layers, in order.</summary>
    IReadOnlyList<ILayer<T>> GetNetworkLayers();

    /// <summary>The model's own neighbour sample sizes, the layer next to the input first, or null for all neighbours.</summary>
    int[]? DefaultNeighborSampleSizes { get; }

    /// <summary>Whether the model's paper trains without the held-out nodes of a graph.</summary>
    bool HidesHeldOutNodes { get; }

    /// <summary>Whether the model returns one row per graph, and so learns from graph labels, not one row per node.</summary>
    bool PredictsWholeGraphs { get; }

    /// <summary>The seed in the model's options, or null.</summary>
    int? ModelSeed { get; }

    /// <summary>Takes one optimizer step.</summary>
    void TrainOnGraphStep(GraphStep<T> step);

    /// <summary>The loss of predictions, without a training step.</summary>
    T LossOf(Tensor<T> predictions, Tensor<T> labels);

    /// <summary>Sets the graph that later predictions use; null leaves the network without one.</summary>
    void UseGraph(Tensor<T>? graph);
}
