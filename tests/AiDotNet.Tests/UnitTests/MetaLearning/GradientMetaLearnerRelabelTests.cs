using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Issue #2979: gradient-based learners that adapt by inner-loop steps on the support set must follow relabeled support
/// labels. The episode is the issue's 3-way 2-shot episode; the network is one Dense(3) layer set to the identity, so
/// its outputs are raw scores (no softmax). Relabeling 0 -> 2, 1 -> 0, 2 -> 1 makes the reference answer (numpy
/// nearest centroid, and MAML with the same 10 steps at rate 0.5) [2, 0, 1, 2, 0, 1]. OpenMAML and BayProNet scored
/// those raw outputs with categorical cross-entropy, which clamps every score at or below zero to epsilon: those
/// scores got no gradient and both predicted [0, 0, 2, 0, 0, 2].
/// </summary>
public class GradientMetaLearnerRelabelTests
{
    private static readonly double[,] SupportX = { { 3, 0.2, 0 }, { 2.8, -0.1, 0.3 }, { 0.1, 3, 0.2 }, { -0.2, 3.1, 0 }, { 0, 0.3, 2.9 }, { 0.2, 0, 3.2 } };
    private static readonly int[] SupportY = { 0, 0, 1, 1, 2, 2 };
    private static readonly double[,] QueryX = { { 2.9, 0.1, 0.1 }, { 0.1, 2.7, -0.1 }, { 0.2, 0.1, 3.0 }, { 3.1, 0.3, -0.2 }, { -0.1, 3.2, 0.2 }, { 0.1, -0.2, 2.8 } };
    private static readonly int[] QueryY = { 0, 1, 2, 0, 1, 2 };

    private static Tensor<double> T(double[,] a) { var t = new Tensor<double>(new[] { a.GetLength(0), a.GetLength(1) }); for (int i = 0; i < a.GetLength(0); i++) for (int j = 0; j < a.GetLength(1); j++) t[i, j] = a[i, j]; return t; }

    private static Tensor<double> L(int[] y, int[] r, bool oneHot)
    {
        if (!oneHot) return new Tensor<double>(new[] { y.Length }, new Vector<double>(y.Select(v => (double)r[v]).ToArray()));
        var t = new Tensor<double>(new[] { y.Length, 3 }); for (int i = 0; i < y.Length; i++) t[i, r[y[i]]] = 1; return t;
    }

    private static NeuralNetwork<double> Net()
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 3,
            layers: new List<ILayer<double>> { new DenseLayer<double>(3) }) { RandomSeed = 3 });
        net.Predict(new Tensor<double>(new[] { 1, 3 }));
        net.SetParameters(new Vector<double>(new double[] { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 }));
        return net;
    }

    private static MetaLearningTask<double, Tensor<double>, Tensor<double>> Task(int[] r, bool oneHot) => new()
    {
        SupportSetX = T(SupportX), QuerySetX = T(QueryX), SupportSetY = L(SupportY, r, oneHot), QuerySetY = L(QueryY, r, oneHot),
        NumWays = 3, NumShots = 2, NumQueryPerClass = 2
    };

    private static readonly int[] Relabel = { 2, 0, 1 };
    private static readonly int[] Expected = { 2, 0, 1, 2, 0, 1 };

    private static int[] Argmax(IModel<Tensor<double>, Tensor<double>, AiDotNet.Models.ModelMetadata<double>> adapted)
    {
        var p = adapted.Predict(T(QueryX)).ToArray();
        Assert.Equal(18, p.Length);
        return Enumerable.Range(0, 6).Select(i => Enumerable.Range(0, 3).OrderByDescending(k => p[i * 3 + k]).First()).ToArray();
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void OpenMAML_follows_relabeled_support_labels(bool oneHot)
    {
        var learner = new OpenMAMLAlgorithm<double, Tensor<double>, Tensor<double>>(
            new OpenMAMLOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 10, Seed = 7 });
        Assert.Equal(Expected, Argmax(learner.Adapt(Task(Relabel, oneHot))));
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void BayProNet_follows_relabeled_support_labels(bool oneHot)
    {
        var learner = new BayProNetAlgorithm<double, Tensor<double>, Tensor<double>>(
            new BayProNetOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 10, Seed = 7 });
        Assert.Equal(Expected, Argmax(learner.Adapt(Task(Relabel, oneHot))));
    }

    /// <summary>
    /// MAML with a raw-score network uses that network's loss (mean squared error). Class-index labels [n] against
    /// scores [n, 3] threw "Tensor shapes must match"; they are now one-hot encoded for that loss, so index labels give
    /// the same adaptation as one-hot labels and follow the relabeled support set.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void MAML_with_class_index_labels_adapts_like_one_hot_labels()
    {
        MAMLAlgorithm<double, Tensor<double>, Tensor<double>> Learner() => new(
            new MAMLOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 10, Seed = 7 });
        var indexScores = Learner().Adapt(Task(Relabel, oneHot: false)).Predict(T(QueryX)).ToArray();
        var oneHotScores = Learner().Adapt(Task(Relabel, oneHot: true)).Predict(T(QueryX)).ToArray();
        Assert.Equal(oneHotScores.Length, indexScores.Length);
        for (int i = 0; i < indexScores.Length; i++) Assert.Equal(oneHotScores[i], indexScores[i], 10);
        Assert.Equal(Expected, Argmax(Learner().Adapt(Task(Relabel, oneHot: false))));
    }
}
