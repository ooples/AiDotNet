using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Each neural process variant builds its own paper's architecture. The variants used to share one attentive head
/// (TNP, RCNP, ConvCNP, SwinTNP, SteerCNP and EquivCNP had the same head; ConvNP and LBANP had another), so with one
/// seed on one task they returned bitwise-identical losses and predictions.
/// </summary>
public class NeuralProcessVariantArchitectureTests
{
    private const int Seed = 8;
    private const int Width = 8;

    private static IEnumerable<(string Name, Func<LinearVectorModel, IMetaLearner<double, Matrix<double>, Vector<double>>> Create)> Variants()
    {
        yield return ("TNP", m => new TNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new TNPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
        yield return ("RCNP", m => new RCNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new RCNPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
        yield return ("ConvCNP", m => new ConvCNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new ConvCNPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
        yield return ("SwinTNP", m => new SwinTNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new SwinTNPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
        yield return ("SteerCNP", m => new SteerCNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new SteerCNPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
        yield return ("EquivCNP", m => new EquivCNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new EquivCNPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
        yield return ("ConvNP", m => new ConvNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new ConvNPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
        yield return ("LBANP", m => new LBANPAlgorithm<double, Matrix<double>, Vector<double>>(
            new LBANPOptions<double, Matrix<double>, Vector<double>>(m) { RepresentationDim = Width, Seed = Seed }));
    }

    private static LinearVectorModel Backbone()
    {
        var model = new LinearVectorModel(3);
        model.SetParameters(new Vector<double>(new[] { 0.8, -0.6, 0.3, 0.1 }.Take(model.GetParameters().Length).ToArray()));
        return model;
    }

    private static MetaLearningTask<double, Matrix<double>, Vector<double>> Task(bool classification)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1773);
        var supportX = new Matrix<double>(6, 3);
        var queryX = new Matrix<double>(4, 3);
        var supportY = new Vector<double>(6);
        var queryY = new Vector<double>(4);
        for (int i = 0; i < 6; i++)
        {
            for (int j = 0; j < 3; j++) supportX[i, j] = rng.NextDouble() * 2 - 1;
            supportY[i] = classification ? i % 2 : Math.Sin(3 * supportX[i, 0]) + supportX[i, 1];
        }

        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 3; j++) queryX[i, j] = rng.NextDouble() * 2 - 1;
            queryY[i] = classification ? i % 2 : Math.Sin(3 * queryX[i, 0]) + queryX[i, 1];
        }

        return new MetaLearningTask<double, Matrix<double>, Vector<double>>
        {
            SupportSetX = supportX, SupportSetY = supportY, QuerySetX = queryX, QuerySetY = queryY,
            NumWays = classification ? 2 : 1, NumShots = classification ? 3 : 6, NumQueryPerClass = classification ? 2 : 4,
        };
    }

    private static Dictionary<string, (double Loss, double[] Prediction)> Run(bool classification)
    {
        var task = Task(classification);
        var batch = new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { task });
        var results = new Dictionary<string, (double, double[])>();
        foreach (var (name, create) in Variants())
        {
            var learner = create(Backbone());
            double loss = learner.MetaTrain(batch);
            Assert.True(!double.IsNaN(loss) && !double.IsInfinity(loss), $"{name} loss is not finite: {loss}");
            var prediction = learner.Adapt(task).Predict(task.QuerySetX).ToArray();
            Assert.All(prediction, p => Assert.True(!double.IsNaN(p) && !double.IsInfinity(p), $"{name} predicted {p}"));
            results[name] = (loss, prediction);
        }

        return results;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Variants_GiveDifferentLosses_OnTheSameSeedAndTask(bool classification)
    {
        var results = Run(classification);
        var names = results.Keys.ToArray();
        for (int a = 0; a < names.Length; a++)
        {
            for (int b = a + 1; b < names.Length; b++)
            {
                Assert.False(
                    results[names[a]].Loss == results[names[b]].Loss,
                    $"{names[a]} and {names[b]} gave the same loss {results[names[a]].Loss:R}: they share one architecture.");
            }
        }
    }

    [Fact]
    public void Variants_GiveDifferentPredictions_OnTheSameSeedAndTask()
    {
        var results = Run(classification: false);
        var names = results.Keys.ToArray();
        for (int a = 0; a < names.Length; a++)
        {
            for (int b = a + 1; b < names.Length; b++)
            {
                Assert.False(
                    results[names[a]].Prediction.SequenceEqual(results[names[b]].Prediction),
                    $"{names[a]} and {names[b]} predicted the same values: they share one architecture.");
            }
        }
    }
}
