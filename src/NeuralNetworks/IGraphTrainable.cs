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

    /// <summary>How many layers aggregate neighbours.</summary>
    int GraphLayerCount { get; }

    /// <summary>The model's own neighbour sample sizes, the layer next to the input first, or null for all neighbours.</summary>
    int[]? DefaultNeighborSampleSizes { get; }

    /// <summary>Whether the model's paper trains without the held-out nodes of a graph.</summary>
    bool HidesHeldOutNodes { get; }

    /// <summary>Whether the model returns one row per graph, and so learns from graph labels, not one row per node.</summary>
    bool PredictsWholeGraphs { get; }

    /// <summary>The seed in the model's options, or null.</summary>
    int? ModelSeed { get; }

    /// <summary>Takes one optimizer step.</summary>
    /// <param name="nodeFeatures">[nodes, features].</param>
    /// <param name="graph">[nodes, nodes].</param>
    /// <param name="labels">[nodes, outputs].</param>
    /// <param name="labelledRows">The nodes whose labels count, or null for all of them.</param>
    /// <param name="graphIsDirected">Whether the graph is part of the result of <see cref="GraphForSampling"/>.</param>
    /// <param name="graphSizes">The nodes of each graph joined into <paramref name="graph"/>, in order.</param>
    void TrainOnGraphStep(Tensor<T> nodeFeatures, Tensor<T> graph, Tensor<T> labels, int[]? labelledRows, int[] graphSizes, bool graphIsDirected);

    /// <summary>The graph whose rows list the nodes each node collects from; throws when the layers use different directions.</summary>
    Tensor<T> GraphForSampling(Tensor<T> graph);

    /// <summary>The loss of predictions, without a training step.</summary>
    T LossOf(Tensor<T> predictions, Tensor<T> labels);

    /// <summary>Sets the graph that later predictions use; null leaves the network without one.</summary>
    void UseGraph(Tensor<T>? graph);
}
