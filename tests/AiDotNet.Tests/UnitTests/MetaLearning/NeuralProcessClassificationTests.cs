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
/// Neural processes on classification tasks (Garnelo et al. 2018a, section 4.2). On a task of at least two ways whose
/// labels are one-hot rows or class indices, the decoder emits one logit per class and is trained with softmax
/// cross-entropy, so a meta-trained process follows whatever labels its support set gives (as in
/// <see cref="GradientMetaLearnerRelabelTests"/>). A regression task keeps the Gaussian output.
/// </summary>
public class NeuralProcessClassificationTests
{
    private const int Ways = 3;

    // Two support and two query points per class, each near its class's axis.
    private static readonly double[,] SupportX = { { 3, 0.2, 0 }, { 2.8, -0.1, 0.3 }, { 0.1, 3, 0.2 }, { -0.2, 3.1, 0 }, { 0, 0.3, 2.9 }, { 0.2, 0, 3.2 } };
    private static readonly int[] SupportY = { 0, 0, 1, 1, 2, 2 };
    private static readonly double[,] QueryX = { { 2.9, 0.1, 0.1 }, { 0.1, 2.7, -0.1 }, { 0.2, 0.1, 3.0 }, { 3.1, 0.3, -0.2 }, { -0.1, 3.2, 0.2 }, { 0.1, -0.2, 2.8 } };
    private static readonly int[] QueryY = { 0, 1, 2, 0, 1, 2 };

    private static Tensor<double> T(double[,] a)
    {
        var t = new Tensor<double>(new[] { a.GetLength(0), a.GetLength(1) });
        for (int i = 0; i < a.GetLength(0); i++) for (int j = 0; j < a.GetLength(1); j++) t[i, j] = a[i, j];
        return t;
    }

    /// <summary>The labels <paramref name="y"/> renamed by <paramref name="r"/>, one-hot or as class indices.</summary>
    private static Tensor<double> L(int[] y, int[] r, bool oneHot)
    {
        if (!oneHot) return new Tensor<double>(new[] { y.Length }, new Vector<double>(y.Select(v => (double)r[v]).ToArray()));
        var t = new Tensor<double>(new[] { y.Length, Ways });
        for (int i = 0; i < y.Length; i++) t[i, r[y[i]]] = 1;
        return t;
    }

    private static NeuralNetwork<double> Embedding()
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
        NumWays = Ways, NumShots = 2, NumQueryPerClass = 2
    };

    private static readonly int[][] Permutations =
    {
        new[] { 0, 1, 2 }, new[] { 0, 2, 1 }, new[] { 1, 0, 2 }, new[] { 1, 2, 0 }, new[] { 2, 0, 1 }, new[] { 2, 1, 0 },
    };

    private static readonly int[] Relabel = { 2, 0, 1 };
    private static readonly int[] Expected = { 2, 0, 1, 2, 0, 1 };

    private static int[] Argmax(IModel<Tensor<double>, Tensor<double>, AiDotNet.Models.ModelMetadata<double>> adapted)
    {
        var p = adapted.Predict(T(QueryX)).ToArray();
        Assert.Equal(QueryY.Length * Ways, p.Length);
        return Enumerable.Range(0, QueryY.Length).Select(i => Enumerable.Range(0, Ways).OrderByDescending(k => p[i * Ways + k]).First()).ToArray();
    }

    /// <summary>
    /// Meta-trains on episodes whose class names are shuffled every episode, so only the support labels say which
    /// cluster is which class.
    /// </summary>
    private static void MetaTrain(Func<TaskBatch<double, Tensor<double>, Tensor<double>>, double> step, int iterations, bool oneHot)
    {
        var random = new Random(11);
        for (int it = 0; it < iterations; it++)
        {
            var tasks = Enumerable.Range(0, 4)
                .Select(_ => (IMetaLearningTask<double, Tensor<double>, Tensor<double>>)Task(Permutations[random.Next(Permutations.Length)], oneHot))
                .ToArray();
            double loss = step(new TaskBatch<double, Tensor<double>, Tensor<double>>(tasks));
            Assert.False(double.IsNaN(loss));
        }
    }

    private static CNPAlgorithm<double, Tensor<double>, Tensor<double>> Cnp() => new(
        new CNPOptions<double, Tensor<double>, Tensor<double>>(Embedding()) { RepresentationDim = 16, OuterLearningRate = 0.1, RandomSeed = 5 });

    private static NPBMLAlgorithm<double, Tensor<double>, Tensor<double>> Npbml() => new(
        new NPBMLOptions<double, Tensor<double>, Tensor<double>>(Embedding()) { LatentDim = 8, NumSamples = 4, OuterLearningRate = 0.1, RandomSeed = 5 });

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void CNP_follows_relabeled_support_labels(bool oneHot)
    {
        var learner = Cnp();
        MetaTrain(batch => learner.MetaTrain(batch), 300, oneHot);
        Assert.Equal(Expected, Argmax(learner.Adapt(Task(Relabel, oneHot))));
        Assert.Equal(new[] { 0, 1, 2, 0, 1, 2 }, Argmax(learner.Adapt(Task(Permutations[0], oneHot))));
    }

    /// <summary>
    /// NPBML shares the classification path: its decoder emits class logits trained with softmax cross-entropy. Its
    /// decoder is linear in <c>[z, latent]</c>, so a task's latent only shifts each class's score by the same amount for
    /// every query and cannot bind a cluster to a relabeled class (that needs the CNP family's nonlinear decoder); it
    /// learns a fixed labeling.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void NPBML_learns_class_logits_with_softmax_cross_entropy(bool oneHot)
    {
        var learner = Npbml();
        var identity = Permutations[0];
        for (int it = 0; it < 200; it++)
        {
            learner.MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(
                new IMetaLearningTask<double, Tensor<double>, Tensor<double>>[] { Task(identity, oneHot) }));
        }

        Assert.Equal(new[] { 0, 1, 2, 0, 1, 2 }, Argmax(learner.Adapt(Task(identity, oneHot))));
    }

    /// <summary>
    /// The class logits of index labels and one-hot labels are the same: index labels are one-hot encoded before the
    /// process sees them.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Index_labels_give_the_logits_of_one_hot_labels()
    {
        var indexLogits = Cnp().Adapt(Task(Relabel, oneHot: false)).Predict(T(QueryX)).ToArray();
        var oneHotLogits = Cnp().Adapt(Task(Relabel, oneHot: true)).Predict(T(QueryX)).ToArray();
        Assert.Equal(QueryY.Length * Ways, indexLogits.Length);
        for (int i = 0; i < indexLogits.Length; i++) Assert.Equal(oneHotLogits[i], indexLogits[i], 12);
    }

    /// <summary>Regression stays the default: continuous targets keep one Gaussian mean per query.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void Regression_tasks_keep_the_Gaussian_mean()
    {
        var task = new MetaLearningTask<double, Tensor<double>, Tensor<double>>
        {
            SupportSetX = T(SupportX), QuerySetX = T(QueryX),
            SupportSetY = new Tensor<double>(new[] { 6 }, new Vector<double>(new[] { 0.3, -1.2, 2.5, 0.7, 1.1, -0.4 })),
            QuerySetY = new Tensor<double>(new[] { 6 }, new Vector<double>(new[] { 0.1, 0.9, -0.6, 1.4, 0.2, 0.5 })),
            NumWays = Ways, NumShots = 2, NumQueryPerClass = 2
        };
        var learner = Cnp();
        learner.MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(new IMetaLearningTask<double, Tensor<double>, Tensor<double>>[] { task }));
        Assert.Equal(QueryY.Length, learner.Adapt(task).Predict(T(QueryX)).Length);
    }
}
