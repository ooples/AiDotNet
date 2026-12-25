using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Basic;
using AiDotNet.Preprocessing.DataPreparation.Splitting.CrossValidation;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Stratified;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>A splitter follows the same rule on tensors as on matrices.</summary>
public class TensorDataSplitterTests
{
    // Every value of sample i is i, so a selected sample can be told from another.
    private static Tensor<double> Samples(int count)
    {
        var samples = new Tensor<double>(new[] { count, 2, 3 });
        for (int i = 0; i < samples.Length; i++) samples[i / 6, i / 3 % 2, i % 3] = i / 6;
        return samples;
    }

    private static int[] Ids(Tensor<double>? samples)
    {
        Assert.NotNull(samples);
        double[] values = samples.ToArray();
        Assert.Equal(new[] { 2, 3 }, samples.Shape.ToArray().Skip(1));
        return Enumerable.Range(0, samples.Shape[0]).Select(i =>
        {
            Assert.All(values.Skip(i * 6).Take(6), value => Assert.Equal(values[i * 6], value));
            return (int)values[i * 6];
        }).ToArray();
    }

    [Fact]
    public void TheSizesOfTheSplitter_HoldForTensors_AndTheDataKeepsItsShape()
    {
        var x = Samples(10);
        var splitter = new TrainValTestSplitter<double>(trainSize: 0.5, validationSize: 0.2, shuffle: false);
        for (int again = 0; again < 2; again++)
        {
            var split = splitter.SplitTensor(x, x);
            Assert.Equal(new[] { 0, 1, 2, 3, 4 }, Ids(split.XTrain));
            Assert.Equal(new[] { 5, 6 }, Ids(split.XValidation));
            Assert.Equal(new[] { 7, 8, 9 }, Ids(split.XTest));
            Assert.Equal(Ids(split.XTest), Ids(split.yTest));
            Assert.Equal(new[] { 10, 2, 3 }, x.Shape.ToArray());
        }
    }

    [Fact]
    public void Folds_TestEachSampleOnce()
    {
        var folds = new KFoldSplitter<double>(k: 4, shuffle: true, randomSeed: 1).GetTensorSplits(Samples(12)).ToArray();
        Assert.Equal(4, folds.Length);
        Assert.Equal(Enumerable.Range(0, 12), folds.SelectMany(fold => Ids(fold.XTest)).OrderBy(id => id));
        Assert.All(folds, fold => Assert.Empty(Ids(fold.XTrain).Intersect(Ids(fold.XTest))));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStratifiedSplit_ReadsTheClassesOfTensors(bool oneHot)
    {
        const int count = 40;
        int Class(int id) => id < 30 ? 0 : 1;
        var labels = new Tensor<double>(new[] { count, oneHot ? 2 : 1 });
        for (int i = 0; i < count; i++) labels[i, oneHot ? Class(i) : 0] = oneHot ? 1 : Class(i);

        var split = new StratifiedTrainTestSplitter<double>(testSize: 0.2, randomSeed: 1).SplitTensor(Samples(count), labels);
        int[] test = Ids(split.XTest);
        Assert.Equal(6, test.Count(id => Class(id) == 0));
        Assert.Equal(2, test.Count(id => Class(id) == 1));
    }
}
