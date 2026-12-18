using System;
using System.Collections.Generic;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DimensionalityReduction;
using AiDotNet.Preprocessing.FeatureSelection;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Preprocessing.ImbalancedLearning;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Safety;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using AiDotNet.WaveletFunctions;
using Xunit;

namespace AiDotNetTests.UnitTests.Performance;

/// <summary>
/// Regression tests for the direct span paths reviewed on PR 3108 (group C): each one pins the case the
/// review found, usually against the engine path the same helper takes under a gradient tape.
/// </summary>
public class PR3108ReviewGroupCTests
{
    [Fact]
    public void NearestNeighbors_LargeK_SortPathMatchesEnginePath()
    {
        // 1-D points 0..n-1: every row has a tie at each distance (i - d and i + d), resolved by index.
        int n = 120;
        var dist = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                dist[i * n + j] = Math.Abs(i - j);
        var distances = new Tensor<double>(dist, new[] { n, n });

        var fast = DimensionalityReductionOps.NearestNeighbors(distances, n - 1);
        Tensor<int> reference;
        using (new GradientTape<double>())
            reference = DimensionalityReductionOps.NearestNeighbors(distances, n - 1);

        Assert.Equal(new[] { n, n - 1 }, fast.Shape.ToArray());
        Assert.Equal(reference.ToArray(), fast.ToArray());
        Assert.Equal(new[] { 4, 6, 3, 7 }, new[] { fast[5, 0], fast[5, 1], fast[5, 2], fast[5, 3] });

        var fastF = DimensionalityReductionOps.NearestNeighbors(distances.Cast<float>(), 50);
        Tensor<int> referenceF;
        using (new GradientTape<float>())
            referenceF = DimensionalityReductionOps.NearestNeighbors(distances.Cast<float>(), 50);
        Assert.Equal(referenceF.ToArray(), fastF.ToArray());
    }

    [Fact]
    public void ExpandedOutputs_RejectShapesPastIntRange()
    {
        Assert.Throws<OverflowException>(() => DimensionalityReductionOps.SeededPowerIterationStarts<double>(1, 65536, 65536, 0.5));
        Assert.Throws<OverflowException>(() => DimensionalityReductionOps.Uniform<double>(new Random(1), 65536, 65537));
        Assert.Throws<OverflowException>(() => WrapperScoringOps.MembershipRows<double>(
            new List<int[]> { new[] { 0 }, new[] { 1 }, new[] { 2 } }, int.MaxValue / 2));
        var a = new Tensor<int>(new[] { 0, 0 }, new[] { 2, 1 });
        var b = new Tensor<int>(new[] { 0, 0 }, new[] { 2 });
        Assert.Throws<OverflowException>(() => FeatureSelectionInformationOps.JointCounts<double>(a, 65536, b, 65536));
        Assert.Throws<OverflowException>(() => FeatureSelectionInformationOps.MutualInformationBits<double>(a, 65536, b, 65536));
        Assert.Throws<OverflowException>(() => TimeSeriesEngineOps<double>.Toeplitz(new Vector<double>(3), 65536));
        Assert.Throws<OverflowException>(() => TimeSeriesEngineOps<double>.LagMatrix(new Vector<double>(3), 65536, 0, 65536));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void EqualWidthBins_NonFiniteInputsFollowEnginePath(int mode)
    {
        foreach (var column in new[] { new[] { double.NaN, 0.0, 2.0 }, new[] { 0.0, double.NaN, 2.0 }, new[] { 0.0, double.PositiveInfinity, 2.0 } })
        {
            var x = new Tensor<double>(column, new[] { 3, 1 });
            Func<Tensor<int>> run = mode switch
            {
                0 => () => FeatureSelectionInformationOps.EqualWidthBins(x, 3),
                1 => () => FeatureSelectionInformationOps.EqualWidthBinsExactRange(x, 3),
                _ => () => FeatureSelectionInformationOps.EqualWidthBinsPaddedWidth(x, 3),
            };
            var fast = run();
            Tensor<int> reference;
            using (new GradientTape<double>())
                reference = run();
            Assert.Equal(reference.ToArray(), fast.ToArray());
        }
    }

    [Fact]
    public void JointCounts_FloatCountsPastTwoToThe24AreExact()
    {
        int n = 16_777_218;
        var a = new Tensor<int>(new int[n], new[] { n, 1 });
        var b = new Tensor<int>(new int[n], new[] { n });
        var counts = FeatureSelectionInformationOps.JointCounts<float>(a, 1, b, 1);
        Assert.Equal(16_777_218f, counts.GetFlat(0));
    }

    [Fact]
    public void SlidingExtrema_NaNInputsFollowEnginePath()
    {
        foreach (var row in new[] { new[] { 1.0, double.NaN, 5.0 }, new[] { 5.0, double.NaN, 1.0 } })
        {
            var x = new Tensor<double>(row, new[] { 1, 3 });
            var fastMax = FeatureSelectionTensorOps.SlidingMax(x, 1);
            var fastMin = FeatureSelectionTensorOps.SlidingMin(x, 1);
            Tensor<double> refMax, refMin;
            using (new GradientTape<double>())
            {
                refMax = FeatureSelectionTensorOps.SlidingMax(x, 1);
                refMin = FeatureSelectionTensorOps.SlidingMin(x, 1);
            }

            Assert.Equal(refMax.ToArray(), fastMax.ToArray());
            Assert.Equal(refMin.ToArray(), fastMin.ToArray());
        }
    }

    [Fact]
    public void AbsTargetCorrelations_HugeFiniteColumnDoesNotOverflowItsMean()
    {
        var dataF = new Matrix<float>(3, 1);
        dataF[0, 0] = float.MaxValue;
        dataF[1, 0] = float.MaxValue;
        dataF[2, 0] = 0f;
        var targetF = new Vector<float>(new[] { 0f, 1f, 2f });
        var rF = PopulationSearchOps.AbsTargetCorrelations(dataF, targetF, -1f);
        Assert.Equal(Math.Sqrt(3) / 2, rF.GetFlat(0), 4);

        var dataD = new Matrix<double>(3, 1);
        dataD[0, 0] = double.MaxValue;
        dataD[1, 0] = double.MaxValue;
        dataD[2, 0] = 0.0;
        var rD = PopulationSearchOps.AbsTargetCorrelations(dataD, new Vector<double>(new[] { 0.0, 1.0, 2.0 }), -1.0);
        Assert.Equal(Math.Sqrt(3) / 2, rD.GetFlat(0), 12);

        // Near-constant columns keep the original-units variance cutoff.
        var flat = new Matrix<double>(3, 1);
        flat[0, 0] = 1.0;
        flat[1, 0] = 1.0 + 1e-6;
        flat[2, 0] = 1.0;
        Assert.Equal(-1.0, PopulationSearchOps.AbsTargetCorrelations(flat, new Vector<double>(new[] { 0.0, 1.0, 2.0 }), -1.0).GetFlat(0));
    }

    [Fact]
    public void StandardizeColumns_FloatCentersWithTheMeanItScaledBy()
    {
        var x = new Tensor<float>(new[] { 16777216f, 16777218f }, new[] { 2, 1 });
        var result = SelectorTensorOps.StandardizeColumns(x);
        Assert.Equal(new[] { -1f, 1f }, result.ToArray());
    }

    [Fact]
    public void ResamplingDistances_ZeroColumnsStillRejectsBadCandidates()
    {
        var data = new Tensor<double>(new[] { 3, 0 });
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() => ResamplingTensorOps.Distances(data, 0, new[] { 5 }));
        Assert.Equal("candidates", ex.ParamName);
        Assert.Equal(new[] { 0.0, 0.0 }, ResamplingTensorOps.Distances(data, 0, new[] { 1, 2 }).ToArray());
    }

    [Fact]
    public void RowNorms_SubnormalRowsAndTape()
    {
        var x = new Tensor<double>(new[] { double.Epsilon, double.Epsilon, 3.0, 4.0 }, new[] { 2, 2 });
        var norms = PreprocessingTensorOps.RowNorms(x);
        Assert.False(double.IsInfinity(norms.GetFlat(0)));
        Assert.Equal(double.Epsilon * Math.Sqrt(2.0), norms.GetFlat(0));
        Assert.Equal(5.0, norms.GetFlat(1));

        var xf = new Tensor<float>(new[] { float.Epsilon, float.Epsilon }, new[] { 1, 2 });
        Assert.Equal(float.Epsilon * (float)Math.Sqrt(2.0), PreprocessingTensorOps.RowNorms(xf).GetFlat(0));

        // Under a tape the engine path runs (and gives the same value).
        Tensor<double> taped;
        using (new GradientTape<double>())
            taped = PreprocessingTensorOps.RowNorms(new Tensor<double>(new[] { 3.0, 4.0 }, new[] { 1, 2 }));
        Assert.Equal(5.0, taped.GetFlat(0), 12);
    }

    [Fact]
    public void ScalerHelpers_RejectShortParameterVectors()
    {
        var data = new Matrix<double>(2, 3);
        var three = new Vector<double>(new[] { 1.0, 1.0, 1.0 });
        var two = new Vector<double>(new[] { 1.0, 1.0 });
        Assert.Throws<ArgumentException>(() => ScalerTensorOps.ShiftThenScale(data, three, two));
        Assert.Throws<ArgumentException>(() => ScalerTensorOps.ScaleThenShift(data, two, three));
        var x = new Tensor<double>(new[] { 2, 3 });
        Assert.Throws<ArgumentException>(() => ScalerTensorOps.ClipColumns(x, two, three));
        Assert.Throws<ArgumentException>(() => ScalerTensorOps.ClipColumns(x, three, two));
    }

    [Fact]
    public void NanColumnExtrema_KeepInfiniteObservations()
    {
        var x = new Tensor<double>(new[] { double.NegativeInfinity, double.PositiveInfinity, double.NaN }, new[] { 1, 3 });
        var max = ScalerTensorOps.NanColumnMax(x);
        var min = ScalerTensorOps.NanColumnMin(x);
        Assert.Equal(new[] { double.NegativeInfinity, double.PositiveInfinity, double.MinValue }, max.ToArray());
        Assert.Equal(new[] { double.NegativeInfinity, double.PositiveInfinity, double.MaxValue }, min.ToArray());

        var xf = new Tensor<float>(new[] { float.NegativeInfinity, float.PositiveInfinity, float.NaN }, new[] { 1, 3 });
        Assert.Equal(new[] { float.NegativeInfinity, float.PositiveInfinity, float.MinValue }, ScalerTensorOps.NanColumnMax(xf).ToArray());
        Assert.Equal(new[] { float.NegativeInfinity, float.PositiveInfinity, float.MaxValue }, ScalerTensorOps.NanColumnMin(xf).ToArray());
    }

    [Fact]
    public void MaskedArgMaxFirst_NegativeInfinityIsReturnedAsItself()
    {
        var (idx, value) = RegressionEngineOps.MaskedArgMaxFirst(new Vector<double>(new[] { double.NegativeInfinity }), null, null);
        Assert.Equal(0, idx);
        Assert.Equal(double.NegativeInfinity, value);

        var (idxF, valueF) = RegressionEngineOps.MaskedArgMaxFirst(new Vector<float>(new[] { float.NegativeInfinity }), null, null);
        Assert.Equal(0, idxF);
        Assert.Equal(float.NegativeInfinity, valueF);

        // Same answers as the engine path, including an eligible -Infinity beside an excluded entry.
        var values = new Vector<double>(new[] { double.NegativeInfinity, 5.0 });
        var allowed = new[] { true, false };
        var fast = RegressionEngineOps.MaskedArgMaxFirst(values, null, allowed);
        (int, double) reference;
        using (new GradientTape<double>())
            reference = RegressionEngineOps.MaskedArgMaxFirst(values, null, allowed);
        Assert.Equal(reference, fast);
    }

    [Fact]
    public void AutocorrelationPitch_SmallTailEnergyAfterLargeHeadIsKept()
    {
        var frame = new double[512];
        frame[0] = 1.0;
        for (int i = 100; i <= 500; i += 100) frame[i] = 1e-8;
        var frames = new Tensor<double>(frame, new[] { 1, 512 });

        // Lags 32..300: lag 300 has normalized correlation 1e-8 / sqrt(2e-16) ~ 0.707, the largest.
        var pitch = SafetyTensorOps<double>.AutocorrelationPitch(frames, 16000, 301);
        Assert.Equal(16000.0 / 300, pitch.GetFlat(0), 9);

        Tensor<double> reference;
        using (new GradientTape<double>())
            reference = SafetyTensorOps<double>.AutocorrelationPitch(frames, 16000, 301);
        Assert.Equal(reference.GetFlat(0), pitch.GetFlat(0), 9);
    }

    [Fact]
    public void WindowSums_LargeValueLeavingTheWindowDoesNotZeroLaterSums()
    {
        var values = new double[40];
        values[0] = 1e20;
        for (int i = 1; i < values.Length; i++) values[i] = 1.0;
        var sums = TimeSeriesEngineOps<double>.WindowSums(new Vector<double>(values), 33);
        Assert.Equal(1e20, sums[0]);
        for (int k = 1; k < sums.Length; k++) Assert.Equal(33.0, sums[k]);
    }

    [Fact]
    public void EncodeBatch_PassesNullOptionsToEncodeOverrides()
    {
        var vocab = new Vocabulary(new Dictionary<string, int> { ["[PAD]"] = 0, ["[CLS]"] = 1, ["[SEP]"] = 2, ["[UNK]"] = 3, ["a"] = 4 });
        var tok = new OptionsRecordingTokenizer(vocab);
        tok.EncodeBatch(new List<string> { "a", "a" });
        Assert.Equal(2, tok.Received.Count);
        Assert.All(tok.Received, o => Assert.Null(o));

        // An override mutating what it received cannot change later default encodes.
        var plain = tok.Encode("a");
        Assert.Equal(new[] { "[CLS]", "a", "[SEP]" }, plain.Tokens);
    }

    [Fact]
    public void PeriodicCorrelate_NegativeStrideWrapsIndices()
    {
        int n = 8;
        var input = new double[n];
        for (int i = 0; i < n; i++) input[i] = i + 1;
        var filter = new[] { 1.0, 10.0, 100.0 };
        var result = WaveletEngineOps<double>.PeriodicCorrelate(new Vector<double>(input), new Vector<double>(filter), -1, 4);
        for (int i = 0; i < 4; i++)
        {
            double expected = 0;
            for (int j = 0; j < filter.Length; j++)
                expected += filter[j] * input[(((-i + j) % n) + n) % n];
            Assert.Equal(expected, result[i]);
        }
    }

    private sealed class OptionsRecordingTokenizer : TokenizerBase
    {
        public List<EncodingOptions?> Received { get; } = new List<EncodingOptions?>();

        public OptionsRecordingTokenizer(Vocabulary vocab)
            : base(vocab, SpecialTokens.Bert())
        {
        }

        public override TokenizationResult Encode(string text, EncodingOptions? options = null)
        {
            Received.Add(options);
            if (options is not null) options.AddSpecialTokens = false;
            return base.Encode(text, options);
        }

        public override List<string> Tokenize(string text)
            => new List<string>(text.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries));

        protected override string CleanupTokens(List<string> tokens) => string.Join(" ", tokens);
    }
}
