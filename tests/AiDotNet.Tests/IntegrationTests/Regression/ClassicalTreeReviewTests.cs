using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Classification.Boosting;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TreeBoosting;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

public class ClassicalTreeReviewTests
{
    [Fact]
    public void SplitCannotTakeChildrenFromTheNextTreeBlock()
    {
        var tree = new DecisionTreeRegression<double>();
        var parameters = new Vector<double>(new double[] { 1, 0, 0, 0, 0, 1, 0, 0, 0, 1 });
        Assert.Throws<ArgumentException>(() => tree.WithParameters(parameters));
    }

    [Fact]
    public void FriedmanSplitPreservesSmallDifferencesAboveALargeOffset()
    {
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions
        {
            MaxDepth = 1, SplitCriterion = SplitCriterion.FriedmanMSE
        });
        var x = new Matrix<double>(2, 1);
        x[1, 0] = 1;
        double[] y = { 1_000_000_000, 1_000_000_001 };
        tree.Train(x, new Vector<double>(y));
        Assert.Equal(y, tree.Predict(x).ToArray());
    }

    [Fact]
    public void FailedRefitPreservesThePredictionLinkAcrossSerialization()
    {
        var options = new HistGradientBoostingOptions { NumberOfIterations = 1, MinSamplesLeaf = 1 };
        var model = new HistGradientBoostingRegression<double>(options);
        var x = new Matrix<double>(4, 1);
        var y = new Vector<double>(new double[] { -1, 2, 3, 4 });
        model.Train(x, y);
        var expected = model.Predict(x).ToArray();
        options.Loss = HistGradientBoostingLoss.Gamma;
        Assert.Throws<ArgumentException>(() => model.Train(x, y));
        Assert.Equal(expected, model.Predict(x).ToArray());
        var restored = new HistGradientBoostingRegression<double>();
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected, restored.Predict(x).ToArray());
    }

    [Fact]
    public void LabelsKeepIntegerPrecision()
    {
        long[] labels = { 9007199254740992L, 9007199254740993L };
        var model = new HistGradientBoostingClassifier<long>(new HistGradientBoostingClassifierOptions<long>
        {
            NumberOfIterations = 1, MinSamplesLeaf = 1
        });
        model.Train(new Matrix<long>(2, 1), new Vector<long>(labels));
        Assert.Equal(labels, model.ClassLabels!.ToArray());
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void MedianRenewalPreservesMonotonicity(int maxLeaves)
    {
        var columns = new[] { new double[] { 0, 0, 0, 0, 1, 1 }, new double[] { 0, 1, 1, 1, 0, 1 } };
        var settings = new HistogramBoostingSettings
        {
            Seed = 1, MaxBins = 255, NumberOfIterations = 1, LearningRate = 1, MaxLeafNodes = maxLeaves,
            MinSamplesLeaf = 1, MaxFeatures = 1, MonotonicConstraints = new[] { 1, 0 }, NJobs = 1, EarlyStoppingRounds = 10
        };
        var fit = HistogramBooster.Fit(columns, new double[] { 10, -10, -10, -10, 1, 2 }, null,
            QuantileObjective.AbsoluteError(), settings, stratify: false);
        var scores = BoostedTreeModel.FromBytes(fit.ToBytes()).RawScores(columns, 6, new ParallelOptions())[0];
        Assert.True(scores[0] <= scores[4]);
        Assert.True(scores[1] <= scores[5]);
    }

    [Fact]
    public void CyclicTreeIsRejectedAtLoad()
    {
        var node = new BoostedTree.Node { Feature = 0, Left = 0, Right = 0, CategorySet = -1 };
        var tree = new BoostedTree(new[] { node }, Array.Empty<ulong[]>());
        var model = new BoostedTreeModel(1, new[] { 0.0 }, new() { new[] { tree } }, new double[]?[1], ColumnSpreads.Empty(1));
        Assert.Throws<InvalidDataException>(() => BoostedTreeModel.FromBytes(model.ToBytes()));
    }

    [Fact]
    public void LargeFiniteInputsKeepTheirSpreadsAndSmoothedValues()
    {
        var extremes = new[] { -1e308, 1e308 };
        var sorted = ColumnSpreads.Empty(1);
        sorted.SetFromSorted(0, extremes);
        // Spreads use the normal distribution's interquartile range as their unit.
        double expected = 1e308 / 1.3489795003921634;
        Assert.Equal(expected, sorted.Of(SoftTreeSpread.InterquartileRange)[0]);
        Assert.Equal(expected, ColumnSpreads.Measure(new[] { extremes }).Of(SoftTreeSpread.InterquartileRange)[0]);
        Assert.Equal(new[] { 1.5, 2.0, 2.5 }, AdditiveModelFitter.Smooth(new[] { 1.0, 2.0, 3.0 }, 1e308));
        var bins = BinnedData.Create(new[] { new[] { -1.7e308, -1.5e308 } }, null, 255, new[] { false },
            new Random(1), new ParallelOptions());
        Assert.InRange(Assert.Single(bins.Features[0].Edges), -1.7e308, -1.5e308);
    }

    [Fact]
    public void HardFallbackUsesTheTreesBoundaryConvention()
    {
        Assert.Equal(0.0, SoftSplit.LeftWeight(1, 1, 0, false));
        Assert.Equal(1.0, SoftSplit.LeftWeight(1, 1, 0, false, inclusive: true));
        Assert.Equal(1.0, SoftSplit.LeftWeight(double.PositiveInfinity, double.PositiveInfinity, 1, false, inclusive: true));
    }
}
