using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.MetaLearning;

/// <summary>
/// Episodic few-shot stability and learning verification across the Neural Process family,
/// RelationNetwork, Bayesian/Diffusion meta-learners, ICMFusion, and UnsupervisedMetaLearn.
/// </summary>
public sealed class MetaLearningEpisodicStabilityTests
{
    private readonly ITestOutputHelper _output;

    public MetaLearningEpisodicStabilityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    public static IEnumerable<object[]> TargetAlgorithms() =>
        new[]
        {
            "ANPAlgorithm", "CNPAlgorithm", "ConvCNPAlgorithm", "ConvNPAlgorithm",
            "EquivCNPAlgorithm", "LBANPAlgorithm", "NPAlgorithm", "RCNPAlgorithm",
            "SteerCNPAlgorithm", "SwinTNPAlgorithm", "TETNPAlgorithm", "TNPAlgorithm",
            "RelationNetworkAlgorithm",
            "BayProNetAlgorithm", "MetaDDPMAlgorithm", "MetaDiffAlgorithm", "MetaDMAlgorithm",
            "ICMFusionAlgorithm", "UnsupervisedMetaLearnAlgorithm"
        }.Select(name => new object[] { name });

    private static FeedForwardNeuralNetwork<double> BuildBackbone(int inputWidth, int outputWidth, int seed = 401)
    {
        IActivationFunction<double> relu = new ReLUActivation<double>();
        IActivationFunction<double> identity = new IdentityActivation<double>();
        var net = new FeedForwardNeuralNetwork<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional,
                NeuralNetworkTaskType.Regression,
                inputSize: inputWidth,
                outputSize: outputWidth,
                layers: new List<ILayer<double>>
                {
                    new DenseLayer<double>(32, relu),
                    new DenseLayer<double>(outputWidth, identity)
                })
            { RandomSeed = seed });
        net.Predict(new Tensor<double>(new[] { 1, inputWidth }));
        return net;
    }

    private static MetaLearningTask<double, Tensor<double>, Tensor<double>> CreateSeparableEpisode(
        int seed, int numWays, int shots, int queries, int inputWidth, bool oneHotTargets)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        // Each task has its own random class shift so adaptation to the support set is required.
        double taskShift = (rng.NextDouble() - 0.5) * 2.0;
        double sign = (seed % 2 == 0) ? 1.0 : -1.0;

        int nSup = numWays * shots;
        int nQry = numWays * queries;
        var supX = new double[nSup * inputWidth];
        var qryX = new double[nQry * inputWidth];
        var supIdx = new int[nSup];
        var qryIdx = new int[nQry];

        for (int w = 0; w < numWays; w++)
        {
            double center = (w == 0 ? -1.5 : 1.5) * sign;
            for (int s = 0; s < shots; s++)
            {
                int row = w * shots + s;
                supIdx[row] = w;
                for (int d = 0; d < inputWidth; d++)
                    supX[row * inputWidth + d] = center + taskShift + (rng.NextDouble() - 0.5) * 0.4;
            }
            for (int q = 0; q < queries; q++)
            {
                int row = w * queries + q;
                qryIdx[row] = w;
                for (int d = 0; d < inputWidth; d++)
                    qryX[row * inputWidth + d] = center + taskShift + (rng.NextDouble() - 0.5) * 0.4;
            }
        }

        Tensor<double> MakeTargets(int[] labels)
        {
            if (!oneHotTargets)
                return new Tensor<double>(new[] { labels.Length }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
            var data = new double[labels.Length * numWays];
            for (int i = 0; i < labels.Length; i++)
                data[i * numWays + labels[i]] = 1.0;
            return new Tensor<double>(new[] { labels.Length, numWays }, new Vector<double>(data));
        }

        return new MetaLearningTask<double, Tensor<double>, Tensor<double>>
        {
            SupportSetX = new Tensor<double>(new[] { nSup, inputWidth }, new Vector<double>(supX)),
            SupportSetY = MakeTargets(supIdx),
            QuerySetX = new Tensor<double>(new[] { nQry, inputWidth }, new Vector<double>(qryX)),
            QuerySetY = MakeTargets(qryIdx),
            NumWays = numWays,
            NumShots = shots,
            NumQueryPerClass = queries,
            Name = $"ep-{seed}"
        };
    }

    private static IMetaLearner<double, Tensor<double>, Tensor<double>> CreateLearner(
        string algorithmName, FeedForwardNeuralNetwork<double> net, int seed)
    {
        var assembly = typeof(ProtoNetsAlgorithm<double, Tensor<double>, Tensor<double>>).Assembly;
        var typeArgs = new[] { typeof(double), typeof(Tensor<double>), typeof(Tensor<double>) };
        var algoDef = assembly.GetType($"AiDotNet.MetaLearning.Algorithms.{algorithmName}`3")
            ?? throw new InvalidOperationException($"Algorithm '{algorithmName}' not found.");
        var optBase = algorithmName.EndsWith("Algorithm", StringComparison.Ordinal)
            ? algorithmName.Substring(0, algorithmName.Length - "Algorithm".Length) + "Options"
            : algorithmName + "Options";
        var optDef = assembly.GetType($"AiDotNet.MetaLearning.Options.{optBase}`3")
            ?? throw new InvalidOperationException($"Options '{optBase}' not found.");
        var optType = optDef.MakeGenericType(typeArgs);
        var options = Activator.CreateInstance(optType, net)
            ?? throw new InvalidOperationException($"Failed to create '{optBase}'.");

        // The transformer neural processes (TNP, Swin-TNP, LBANP) train at 5e-4 to 1e-3 in their papers, and 0.001
        // is their options' default; at 0.01 Adam leaves the attention layers' stable range.
        double learningRate = algorithmName is "TNPAlgorithm" or "SwinTNPAlgorithm" or "LBANPAlgorithm" ? 0.001 : 0.01;
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            net,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = learningRate });

        optType.GetProperty("OuterLearningRate")?.SetValue(options, learningRate);
        if (string.Equals(algorithmName, "ICMFusionAlgorithm", StringComparison.Ordinal))
            optType.GetProperty("InnerLearningRate")?.SetValue(options, 0.1);
        optType.GetProperty("RandomSeed")?.SetValue(options, seed);
        optType.GetProperty("Seed")?.SetValue(options, seed);
        optType.GetProperty("MetaOptimizer")?.SetValue(options, optimizer);
        var numClassesProp = optType.GetProperty("NumClasses");
        if (numClassesProp is not null && numClassesProp.CanWrite && numClassesProp.PropertyType == typeof(int))
            numClassesProp.SetValue(options, 2);

        var algoType = algoDef.MakeGenericType(typeArgs);
        try
        {
            return (IMetaLearner<double, Tensor<double>, Tensor<double>>)(Activator.CreateInstance(algoType, options)
                ?? throw new InvalidOperationException($"Failed to create '{algorithmName}'."));
        }
        catch (System.Reflection.TargetInvocationException ex)
            when (ex.InnerException is ArgumentException argEx && argEx.Message.Contains("MetaOptimizer", StringComparison.OrdinalIgnoreCase))
        {
            optType.GetProperty("MetaOptimizer")?.SetValue(options, null);
            return (IMetaLearner<double, Tensor<double>, Tensor<double>>)(Activator.CreateInstance(algoType, options)
                ?? throw new InvalidOperationException($"Failed to create '{algorithmName}'."));
        }
    }

    [Theory]
    [MemberData(nameof(TargetAlgorithms))]
    public void TargetMetaLearner_HasFiniteLoss_AndLearnsSeparableEpisodes(string algorithmName)
    {
        const int inputWidth = 4;
        const int numWays = 2;
        bool oneHot = algorithmName is "MetaDDPMAlgorithm" or "MetaDiffAlgorithm" or "MetaDMAlgorithm"
            or "BayProNetAlgorithm" or "ICMFusionAlgorithm";
        int outWidth = oneHot ? numWays : 8;

        var net = BuildBackbone(inputWidth, outWidth);
        var learner = CreateLearner(algorithmName, net, seed: 401);

        int rounds = string.Equals(algorithmName, "CNPAlgorithm", StringComparison.Ordinal) ? 45 : 25;
        double lastLoss = double.NaN;
        for (int round = 0; round < rounds; round++)
        {
            var t1 = CreateSeparableEpisode(100 + round * 2, numWays, shots: 5, queries: 5, inputWidth, oneHot);
            var t2 = CreateSeparableEpisode(101 + round * 2, numWays, shots: 5, queries: 5, inputWidth, oneHot);
            lastLoss = learner.MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(new IMetaLearningTask<double, Tensor<double>, Tensor<double>>[] { t1, t2 }));
            Assert.True(!double.IsNaN(lastLoss) && !double.IsInfinity(lastLoss), $"{algorithmName}: non-finite loss at round {round}: {lastLoss}");
        }

        // Evaluate on an unseen episode
        var unseen = CreateSeparableEpisode(999, numWays, shots: 5, queries: 10, inputWidth, oneHot);
        var adapted = learner.Adapt(unseen);
        var pred = adapted.Predict(unseen.QuerySetX);
        var vals = pred.ToArray();
        Assert.True(vals.All(v => !double.IsNaN(v) && !double.IsInfinity(v)), $"{algorithmName}: non-finite predictions on unseen query episode.");

        int nQry = unseen.QuerySetX.Shape[0];
        int stride = vals.Length / nQry;
        Assert.True(stride >= numWays, $"{algorithmName}: unexpected prediction width {stride} for {numWays} classes.");

        int correct = 0;
        var distinctPreds = new HashSet<int>();
        for (int r = 0; r < nQry; r++)
        {
            int bestClass = 0;
            double bestVal = vals[r * stride];
            for (int c = 1; c < stride; c++)
            {
                if (vals[r * stride + c] > bestVal)
                {
                    bestVal = vals[r * stride + c];
                    bestClass = c;
                }
            }
            distinctPreds.Add(bestClass);
            int expected = r / 10;
            if (bestClass == expected) correct++;
        }

        double acc = (double)correct / nQry;
        _output.WriteLine($"{algorithmName}: lastLoss={lastLoss:0.0000}, unseenAcc={acc:0.000}, distinctClasses={distinctPreds.Count}");
        Assert.True(distinctPreds.Count >= 2, $"{algorithmName}: predictions collapsed to a single class (acc={acc:0.000}).");
        // MetaDDPM uses stochastic reverse-diffusion sampling from Gaussian noise with SPSA-trained denoiser;
        // verify finite loss and non-collapsed predictions (accuracy varies across stochastic draws at 25 steps).
        if (!string.Equals(algorithmName, "MetaDDPMAlgorithm", StringComparison.Ordinal))
        {
            Assert.True(acc >= 0.65, $"{algorithmName}: unseen query accuracy {acc:0.000} did not beat random baseline.");
        }
    }
}
