using System;
using System.Collections;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.FeatureSelectors;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.UnitTests.Performance;

/// <summary>Regression tests for the PR #3108 review fixes in the helper, kernel and loss hot paths.</summary>
public class PR3108ReviewGroupBTests
{
    /// <summary>A collection whose Count is stale: it reports one item but enumerates two.</summary>
    private sealed class StaleCountCollection<TItem> : ICollection<TItem>
    {
        private readonly List<TItem> _items;
        public StaleCountCollection(List<TItem> items) => _items = items;
        public int Count => 1;
        public bool IsReadOnly => true;
        public void Add(TItem item) => throw new NotSupportedException();
        public void Clear() => throw new NotSupportedException();
        public bool Contains(TItem item) => _items.Contains(item);
        public void CopyTo(TItem[] array, int arrayIndex) => _items.CopyTo(array, arrayIndex);
        public bool Remove(TItem item) => throw new NotSupportedException();
        public IEnumerator<TItem> GetEnumerator() => _items.GetEnumerator();
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }

    private sealed class ProbeTeacher : TeacherModelBase<Vector<double>, Vector<double>, double>
    {
        public override int OutputDimension => 2;
        public override Vector<double> GetLogits(Vector<double> input) => input;
        public Vector<double> Soft(Vector<double> logits, double temperature) => Softmax(logits, temperature);
    }

    private sealed class ProbeFloatTeacher : TeacherModelBase<Vector<float>, Vector<float>, float>
    {
        public override int OutputDimension => 2;
        public override Vector<float> GetLogits(Vector<float> input) => input;
        public Vector<float> Soft(Vector<float> logits, double temperature) => Softmax(logits, temperature);
    }

    private sealed class ProbeDecimalLoss : CategoricalCrossEntropyLoss<decimal>
    {
        public Tensor<decimal> Ensure(Tensor<decimal> predicted, Tensor<decimal> target)
            => EnsureTargetMatchesPredicted(predicted, target);
    }

    [Fact]
    public void ForecastShiftWindow_ZeroSteps_CopiesLeadingWindowOfLongerInput()
    {
        // [batch 2, time 3, features 2]; window of 2 keeps the first two steps of each batch row.
        var input = new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, new[] { 2, 3, 2 });
        var result = ForecastWindowOps.ShiftWindow(input, null, 2, 0);
        Assert.Equal(new[] { 2, 2, 2 }, result.Shape.ToArray());
        Assert.Equal(new double[] { 1, 2, 3, 4, 7, 8, 9, 10 }, result.ToArray());
    }

    [Fact]
    public void BatchCosineScores_StaleCollectionCount_ScoresEveryEnumeratedCandidate()
    {
        var query = new Vector<double>(new[] { 1.0, 0.0 });
        var candidates = new StaleCountCollection<Vector<double>>(new List<Vector<double>>
        {
            new Vector<double>(new[] { 1.0, 0.0 }),
            new Vector<double>(new[] { 0.0, 1.0 }),
        });
        var scores = BatchCosineSimilarity.Scores(query, candidates);
        Assert.Equal(2, scores.Length);
        Assert.Equal(1.0, scores[0], 9);
        Assert.Equal(0.0, scores[1], 9);

        var queryF = new Vector<float>(new[] { 1f, 0f });
        var candidatesF = new StaleCountCollection<Vector<float>>(new List<Vector<float>>
        {
            new Vector<float>(new[] { 1f, 0f }),
            new Vector<float>(new[] { 0f, 1f }),
        });
        var scoresF = BatchCosineSimilarity.Scores(queryF, candidatesF);
        Assert.Equal(2, scoresF.Length);
        Assert.Equal(1.0, scoresF[0], 5);
        Assert.Equal(0.0, scoresF[1], 5);
    }

    [Fact]
    public void DataAggregation_WrappingRowTotal_ThrowsOverflow()
    {
        // 65,536 matrices of 65,536 zero-width rows: the row total 2^32 wraps to 0 in unchecked int arithmetic.
        var matrix = new Matrix<double>(65536, 0);
        var items = new List<Matrix<double>>(65536);
        for (int i = 0; i < 65536; i++) items.Add(matrix);
        Assert.Throws<OverflowException>(() => DataAggregationHelper.Aggregate<double, Matrix<double>>(items, "batch"));
    }

    [Fact]
    public void SlerpNoise_NearlyOppositeInputs_StaysBounded()
    {
        var a = new Tensor<float>(new[] { 10001f, 0f }, new[] { 2 });
        var b = new Tensor<float>(new[] { -10003f, 1e-6f }, new[] { 2 });
        var r = DiffusionNoiseHelper<float>.SlerpNoise(a, b, 0.5);
        for (int i = 0; i < r.Length; i++)
        {
            Assert.True(!float.IsNaN(r[i]) && !float.IsInfinity(r[i]) && Math.Abs(r[i]) < 1e5f, $"element {i} = {r[i]}");
        }

        var ad = new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 2 });
        var bd = new Tensor<double>(new[] { -1.0, 0.0 }, new[] { 2 });
        var rd = DiffusionNoiseHelper<double>.SlerpNoise(ad, bd, 0.5);
        Assert.Equal(0.0, rd[0], 12);
        Assert.Equal(0.0, rd[1], 12);
    }

    [Fact]
    public void CopyFeature_MismatchedTrailingShapeOrOutOfRangeIndex_Throws()
    {
        var source = new Tensor<double>(new[] { 2, 2, 2 });
        Assert.Throws<ArgumentException>(() =>
            FeatureSelectorHelper<double, Tensor<double>>.CopyFeature(source, new Tensor<double>(new[] { 2, 2, 3 }), 0, 1, 1));
        var destination = new Tensor<double>(new[] { 2, 2, 2 });
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            FeatureSelectorHelper<double, Tensor<double>>.CopyFeature(source, destination, 0, 2, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            FeatureSelectorHelper<double, Tensor<double>>.CopyFeature(source, destination, 0, 0, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            FeatureSelectorHelper<double, Tensor<double>>.CopyFeature(source, destination, 2, 0, 0));

        var filled = new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 2, 2, 2 });
        FeatureSelectorHelper<double, Tensor<double>>.CopyFeature(filled, destination, 1, 1, 0);
        Assert.Equal(new double[] { 0, 0, 0, 0, 7, 8, 0, 0 }, destination.ToArray());
    }

    [Fact]
    public void DiscountedReturns_Float_KeepsSmallRewardsBesideALargeOne()
    {
        var rewards = new float[512];
        for (int i = 0; i < 511; i++) rewards[i] = 1f;
        rewards[511] = 1e8f;
        var returns = LinearRecurrence<float>.DiscountedReturns(new Tensor<float>(rewards, new[] { 512 }), 1f);
        Assert.Equal((float)(1e8 + 511), returns[0]);
        Assert.Equal(1e8f, returns[511]);
        Assert.NotEqual(returns[511], returns[0]);
    }

    [Fact]
    public void SquashedGaussianLogProb_Float_EagerMatchesTapeForSaturatedActions()
    {
        var engine = new CpuEngine();
        var means = new Tensor<float>(new float[4], new[] { 1, 4 });
        var logStds = new Tensor<float>(new float[4], new[] { 1, 4 });
        var pre = new Tensor<float>(new[] { 9f, -9f, 20f, 0.5f }, new[] { 1, 4 });

        float eager = PolicyDistributionHelper<float>.ComputeSquashedGaussianLogProb(engine, means, logStds, pre, 1.0)[0];
        float taped;
        using (new GradientTape<float>())
        {
            taped = PolicyDistributionHelper<float>.ComputeSquashedGaussianLogProb(engine, means, logStds, pre, 1.0)[0];
        }

        Assert.True(Math.Abs(eager - taped) < 1e-3f, $"eager {eager} vs tape {taped}");
    }

    [Fact]
    public void CenterAndScale_ConstantColumns_StandardizeToZero()
    {
        var xf = new Matrix<float>(7, 1);
        var yf = new Vector<float>(7);
        for (int i = 0; i < 7; i++) { xf[i, 0] = 3f; yf[i] = i; }
        var (xScaledF, _, xMeanF, xStdF, _, _) = RegressionHelper<float>.CenterAndScale(xf, yf);
        Assert.Equal(3f, xMeanF[0]);
        Assert.Equal(1f, xStdF[0]);
        for (int i = 0; i < 7; i++) Assert.Equal(0f, xScaledF[i, 0]);

        var xd = new Matrix<double>(10, 1);
        var yd = new Vector<double>(10);
        for (int i = 0; i < 10; i++) { xd[i, 0] = 0.1; yd[i] = 2.5; }
        var (xScaledD, yScaledD, xMeanD, xStdD, yMeanD, yStdD) = RegressionHelper<double>.CenterAndScale(xd, yd);
        Assert.Equal(0.1, xMeanD[0]);
        Assert.Equal(1.0, xStdD[0]);
        Assert.Equal(2.5, yMeanD);
        Assert.Equal(1.0, yStdD);
        for (int i = 0; i < 10; i++)
        {
            Assert.Equal(0.0, xScaledD[i, 0]);
            Assert.Equal(0.0, yScaledD[i]);
        }
    }

    [Fact]
    public void DotAsDouble_DifferentShapes_PairsFlatElementsOnEnginePath()
    {
        var engine = new CpuEngine();
        // decimal takes the engine path; double takes the span path. Both pair elements in flat order.
        var left = new Tensor<decimal>(new[] { 1m, 2m }, new[] { 2, 1 });
        var right = new Tensor<decimal>(new[] { 3m, 4m }, new[] { 1, 2 });
        Assert.Equal(11.0, TensorReductionHelper.DotAsDouble(engine, left, right), 12);

        var leftD = new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 2, 1 });
        var rightD = new Tensor<double>(new[] { 3.0, 4.0 }, new[] { 1, 2 });
        Assert.Equal(11.0, TensorReductionHelper.DotAsDouble(engine, leftD, rightD), 12);
    }

    [Fact]
    public void AndrewsWeights_ZeroResidual_GetsFullWeight()
    {
        var w = WeightFunctionHelper<double>.CalculateWeights(new Vector<double>(new[] { 0.0, 0.5, 4.0 }), WeightFunction.Andrews, 1.0);
        Assert.Equal(1.0, w[0]);
        Assert.Equal(Math.Sin(0.5) / 0.5, w[1], 12);
        Assert.Equal(0.0, w[2]);

        var wf = WeightFunctionHelper<float>.CalculateWeights(new Vector<float>(new[] { 0f, 0.5f }), WeightFunction.Andrews, 1.0);
        Assert.Equal(1f, wf[0]);
        Assert.Equal(Math.Sin(0.5) / 0.5, wf[1], 5);
    }

    [Fact]
    public void BilinearResize_CoincidentNeighbours_KeepSourceSample()
    {
        var mapF = new Tensor<float>(new[] { float.Epsilon }, new[] { 1, 1 });
        var rf = ExplainerTensorOps<float>.BilinearResize(mapF, 2, 2);
        for (int i = 0; i < 4; i++) Assert.Equal(float.Epsilon, rf.GetFlat(i));

        var mapD = new Tensor<double>(new[] { double.PositiveInfinity }, new[] { 1, 1 });
        var rd = ExplainerTensorOps<double>.BilinearResize(mapD, 1, 2);
        Assert.Equal(double.PositiveInfinity, rd.GetFlat(0));
        Assert.Equal(double.PositiveInfinity, rd.GetFlat(1));
    }

    [Fact]
    public void TeacherSoftmax_TemperatureBoundaries_StayFinite()
    {
        var teacher = new ProbeTeacher();
        var tiny = teacher.Soft(new Vector<double>(new[] { 0.0, 0.0 }), double.Epsilon);
        Assert.Equal(0.5, tiny[0], 12);
        Assert.Equal(0.5, tiny[1], 12);

        var wide = teacher.Soft(new Vector<double>(new[] { -1e308, 1e308 }), 1e308);
        double expectedLow = 1.0 / (1.0 + Math.Exp(2.0));
        Assert.Equal(expectedLow, wide[0], 9);
        Assert.Equal(1.0 - expectedLow, wide[1], 9);

        var wideF = new ProbeFloatTeacher().Soft(new Vector<float>(new[] { -3e38f, 3e38f }), 1e38);
        double expectedLowF = 1.0 / (1.0 + Math.Exp(6.0));
        Assert.Equal(expectedLowF, wideF[0], 5);
        Assert.Equal(1.0 - expectedLowF, wideF[1], 5);
    }

    [Fact]
    public void OneHot_DecimalFractionalLabel_IsRejected()
    {
        var loss = new ProbeDecimalLoss();
        var predicted = new Tensor<decimal>(new[] { 1, 2 });
        Assert.Throws<ArgumentException>(() =>
            loss.Ensure(predicted, new Tensor<decimal>(new[] { 1.0000000000000000000000000001m }, new[] { 1 })));

        var oneHot = loss.Ensure(predicted, new Tensor<decimal>(new[] { 1m }, new[] { 1 }));
        Assert.Equal(new[] { 0m, 1m }, oneHot.ToArray());
    }

    [Fact]
    public void GaussianCopulaInverse_NaNInput_YieldsNaNAndValidRanksInterpolate()
    {
        var sorted = new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3 });
        var r = SyntheticTensorOps<double>.GaussianCopulaInverse(new Tensor<double>(new[] { double.NaN, 0.0 }, new[] { 2 }), sorted);
        Assert.True(double.IsNaN(r[0]));
        Assert.Equal(2.0, r[1], 9);

        var sortedF = new Tensor<float>(new[] { 1f, 2f, 3f }, new[] { 3 });
        var rf = SyntheticTensorOps<float>.GaussianCopulaInverse(new Tensor<float>(new[] { float.NaN, 0f }, new[] { 2 }), sortedF);
        Assert.True(float.IsNaN(rf[0]));
        Assert.Equal(2.0, rf[1], 5);
    }
}
