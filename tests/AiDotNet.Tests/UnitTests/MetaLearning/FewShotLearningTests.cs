using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Few-shot learners on classification tasks they have not seen. Every task has three classes with centers of its own in
/// three of the six inputs; the other three are noise. Nothing about a class carries over to the next task, so without a
/// task's own support set a network can only guess.
/// </summary>
public class FewShotLearningTests
{
    private const int Ways = 3, Inputs = 6, Shots = 5, Queries = 5, Embedding = 16;
    private const double Rate = 0.003;

    private static double Normal(Random random) =>
        Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());

    private static MetaLearningTask<double, Tensor<double>, Tensor<double>> Draw(Random random)
    {
        var centers = Enumerable.Range(0, Ways).Select(_ => Enumerable.Range(0, 3).Select(__ => 1.5 * Normal(random)).ToArray()).ToArray();
        (Tensor<double> X, Tensor<double> Y) Rows(int each)
        {
            var x = new Tensor<double>(new[] { Ways * each, Inputs });
            var y = new Tensor<double>(new[] { Ways * each });
            for (int i = 0; i < Ways * each; i++)
            {
                y[i] = i / each;
                for (int j = 0; j < Inputs; j++) x[i, j] = j < 3 ? centers[i / each][j] + 0.5 * Normal(random) : 1.5 * Normal(random);
            }

            return (x, y);
        }

        var (sx, sy) = Rows(Shots);
        var (qx, qy) = Rows(Queries);
        return new MetaLearningTask<double, Tensor<double>, Tensor<double>>
        {
            SupportSetX = sx, SupportSetY = sy, QuerySetX = qx, QuerySetY = qy, NumWays = Ways, NumShots = Shots, NumQueryPerClass = Queries
        };
    }

    private static FeedForwardNeuralNetwork<double> Network(int outputs)
    {
        IActivationFunction<double> relu = new ReLUActivation<double>(), identity = new IdentityActivation<double>();
        var net = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: outputs,
            layers: new List<ILayer<double>> { new DenseLayer<double>(32, relu), new DenseLayer<double>(outputs, identity) }) { RandomSeed = 3 });
        net.Predict(new Tensor<double>(new[] { 1, Inputs }));
        return net;
    }

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam(FeedForwardNeuralNetwork<double> net) =>
        new(net, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = Rate });

    /// <summary>The fraction of <paramref name="task"/>'s queries that a model adapted to <paramref name="known"/>'s support set gets right.</summary>
    private static double Accuracy(MetaLearnerBase<double, Tensor<double>, Tensor<double>> learner,
        IMetaLearningTask<double, Tensor<double>, Tensor<double>> known, IMetaLearningTask<double, Tensor<double>, Tensor<double>> task)
    {
        var scores = learner.Adapt(known).Predict(task.QueryInput).ToArray();
        Assert.Equal(Ways * Queries * Ways, scores.Length);
        Assert.All(scores, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        return Enumerable.Range(0, Ways * Queries)
            .Average(i => Enumerable.Range(0, Ways).OrderByDescending(k => scores[i * Ways + k]).First() == i / Queries ? 1.0 : 0.0);
    }

    /// <summary>
    /// Practices on <paramref name="rounds"/> rounds of four new tasks, then answers 40 tasks from another random stream,
    /// each with its own support set and with that of the task before it, which says nothing about it.
    /// </summary>
    private static void LearnsUnseenTasks(MetaLearnerBase<double, Tensor<double>, Tensor<double>> learner, int rounds, double atLeast)
    {
        var random = new Random(17);
        for (int round = 0; round < rounds; round++)
        {
            double loss = learner.MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(
                Enumerable.Range(0, 4).Select(_ => (IMetaLearningTask<double, Tensor<double>, Tensor<double>>)Draw(random)).ToArray()));
            Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"The loss of round {round + 1} is {loss}.");
        }

        var unseen = new Random(1000);
        var tasks = Enumerable.Range(0, 41).Select(_ => Draw(unseen)).ToArray();
        double own = Enumerable.Range(1, 40).Average(i => Accuracy(learner, tasks[i], tasks[i]));
        double other = Enumerable.Range(1, 40).Average(i => Accuracy(learner, tasks[i - 1], tasks[i]));
        Assert.True(own >= atLeast, $"Right on {own:P0} of the rows of unseen tasks; chance is 33%, at least {atLeast:P0} was expected.");
        Assert.True(own >= other + 0.15, $"Adapted to a task it is right on {own:P0} of its rows, and without that on {other:P0}.");
    }

    private static MetaLearnerBase<double, Tensor<double>, Tensor<double>> Process(MetaLearningAlgorithmType type)
    {
        var net = Network(Embedding);
        return type switch
        {
            MetaLearningAlgorithmType.CNP => new CNPAlgorithm<double, Tensor<double>, Tensor<double>>(
                new CNPOptions<double, Tensor<double>, Tensor<double>>(net) { RepresentationDim = 32, MetaOptimizer = Adam(net), RandomSeed = 5 }),
            MetaLearningAlgorithmType.TNP => new TNPAlgorithm<double, Tensor<double>, Tensor<double>>(
                new TNPOptions<double, Tensor<double>, Tensor<double>>(net) { RepresentationDim = 32, NumLayers = 2, MetaOptimizer = Adam(net), RandomSeed = 5 }),
            MetaLearningAlgorithmType.LBANP => new LBANPAlgorithm<double, Tensor<double>, Tensor<double>>(
                new LBANPOptions<double, Tensor<double>, Tensor<double>>(net) { RepresentationDim = 32, NumLayers = 1, MetaOptimizer = Adam(net), RandomSeed = 5 }),
            MetaLearningAlgorithmType.RCNP => new RCNPAlgorithm<double, Tensor<double>, Tensor<double>>(
                new RCNPOptions<double, Tensor<double>, Tensor<double>>(net) { RepresentationDim = 32, MetaOptimizer = Adam(net), RandomSeed = 5 }),
            _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Not a neural process of this test.")
        };
    }

    /// <summary>
    /// These were the conditional neural process under another name: the same seed gave exactly its answers. Each now has
    /// its paper's way from the context to a target.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData(MetaLearningAlgorithmType.TNP)]
    [InlineData(MetaLearningAlgorithmType.LBANP)]
    [InlineData(MetaLearningAlgorithmType.RCNP)]
    public void A_neural_process_is_not_the_conditional_one_under_another_name(MetaLearningAlgorithmType type)
    {
        var task = Draw(new Random(7));
        var plain = Process(MetaLearningAlgorithmType.CNP).Adapt(task).Predict(task.QueryInput).ToArray();
        var own = Process(type).Adapt(task).Predict(task.QueryInput).ToArray();
        Assert.Equal(plain.Length, own.Length);
        Assert.True(plain.Zip(own, (a, b) => Math.Abs(a - b)).Max() > 1e-6, $"{type} answers exactly as the conditional neural process.");
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(MetaLearningAlgorithmType.TNP, 400, 0.6)]
    [InlineData(MetaLearningAlgorithmType.LBANP, 800, 0.5)]
    [InlineData(MetaLearningAlgorithmType.RCNP, 300, 0.7)]
    public void A_neural_process_learns_unseen_tasks(MetaLearningAlgorithmType type, int rounds, double atLeast) =>
        LearnsUnseenTasks(Process(type), rounds, atLeast);
}
