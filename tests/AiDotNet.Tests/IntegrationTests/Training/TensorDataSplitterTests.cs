using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Preprocessing.DataPreparation.Splitting.ActiveLearning;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Basic;
using AiDotNet.Preprocessing.DataPreparation.Splitting.CrossValidation;
using AiDotNet.Preprocessing.DataPreparation.Splitting.DomainSpecific;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Specialized;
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

    private static DataSplitterBase<double> ByFeatures(string kind) => kind switch
    {
        "covariate shift" => new CovariateShiftSplitter<double>(testSize: 0.25, shiftStrength: 1.0, randomSeed: 5),
        "out of distribution" => new OutOfDistributionSplitter<double>(testSize: 0.25, randomSeed: 5),
        "similarity" => new SimilarityBasedSplitter<double>(testSize: 0.25, shuffle: false),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    /// <summary>A rule on the feature values selects the same samples of a tensor as of a matrix, by those values.</summary>
    [Theory]
    [InlineData("covariate shift")]
    [InlineData("out of distribution")]
    [InlineData("similarity")]
    public void ARuleOnFeatures_ReadsTheValuesOfTensors(string kind)
    {
        // One sample in four points the other way; its place is no multiple of anything.
        var x = new Tensor<double>(new[] { 8, 2 });
        for (int i = 0; i < 8; i++)
        {
            x[i, 0] = i is 2 or 5 ? -10 - i : 1 + 0.01 * i;
            x[i, 1] = i is 2 or 5 ? 1 : 0;
        }

        var ofMatrix = ByFeatures(kind).Split(x.ToMatrix());
        var ofTensor = ByFeatures(kind).SplitTensor(x);
        Assert.Equal(ofMatrix.TestIndices, ofTensor.TestIndices);
        Assert.Equal(ofMatrix.TrainIndices, ofTensor.TrainIndices);
        Assert.Equal(ofTensor.TestIndices.SelectMany(i => new[] { x[i, 0], x[i, 1] }), ofTensor.XTest.ToArray());

        // Without the values every sample would look the same.
        var blind = ByFeatures(kind).Split(new Matrix<double>(8, 2));
        Assert.NotEqual(blind.TestIndices.OrderBy(i => i), ofTensor.TestIndices.OrderBy(i => i));
        if (kind == "similarity") Assert.Equal(new[] { 2, 5 }, ofTensor.TestIndices.OrderBy(i => i));
    }

    [Fact]
    public void ARuleThatDoesNotLookAtFeatures_DoesNotCopyThem()
    {
        Assert.False(new PoolBasedSplitter<double>().ReadsFeatureValues);
        Assert.False(new PoolBasedSplitter<double>(strategy: PoolBasedSplitter<double>.SelectionStrategy.Stratified).ReadsFeatureValues);
        Assert.True(new PoolBasedSplitter<double>(strategy: PoolBasedSplitter<double>.SelectionStrategy.Diverse).ReadsFeatureValues);
        Assert.True(new SequenceSplitter<double>().ReadsFeatureValues);
        Assert.False(new SequenceSplitter<double>().WithSequenceIds(new[] { 0, 1 }).ReadsFeatureValues);
        Assert.False(new MultiTaskSplitter<double>(taskColumn: 0).ReadsFeatureValues);
        Assert.True(new MultiTaskSplitter<double>(taskColumn: 0, stratifyByTask: true).ReadsFeatureValues);
    }
}
