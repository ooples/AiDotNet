using System;
using AiDotNet.Preprocessing.ImbalancedLearning;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Performance;

/// <summary>
/// Regressions for the PR #3153 review of the imbalanced-learning direct CPU paths. Each case runs the direct path
/// (CPU engine, no tape) and the reference path (an active GradientTape disables every direct path) and requires
/// identical output, plus the hand-computed result where the review stated one.
/// </summary>
public class PR3153ReviewDRegressionTests
{
    private static Matrix<double> ColumnD(params double[] values)
    {
        var m = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) m[i, 0] = values[i];
        return m;
    }

    private static Matrix<float> ColumnF(params float[] values)
    {
        var m = new Matrix<float>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) m[i, 0] = values[i];
        return m;
    }

    private static Vector<double> LabelsD(params double[] values)
    {
        var v = new Vector<double>(values.Length);
        for (int i = 0; i < values.Length; i++) v[i] = values[i];
        return v;
    }

    private static Vector<float> LabelsF(params float[] values)
    {
        var v = new Vector<float>(values.Length);
        for (int i = 0; i < values.Length; i++) v[i] = values[i];
        return v;
    }

    private static (Matrix<T> X, Vector<T> Y) Reference<T>(Func<(Matrix<T>, Vector<T>)> run)
    {
        using (new GradientTape<T>())
        {
            return run();
        }
    }

    // Exact equality (NaN equal to NaN): the direct path must reproduce the reference bit for bit.
    private static void AssertSame<T>((Matrix<T> X, Vector<T> Y) expected, (Matrix<T> X, Vector<T> Y) actual)
    {
        Assert.Equal(expected.Item1.Rows, actual.Item1.Rows);
        Assert.Equal(expected.Item1.Columns, actual.Item1.Columns);
        for (int i = 0; i < expected.Item1.Rows; i++)
            for (int j = 0; j < expected.Item1.Columns; j++)
                Assert.Equal(expected.Item1[i, j], actual.Item1[i, j]);
        Assert.Equal(expected.Item2.Length, actual.Item2.Length);
        for (int i = 0; i < expected.Item2.Length; i++)
            Assert.Equal(expected.Item2[i], actual.Item2[i]);
    }

    [Fact]
    public void ADASYN_NaNDistance_RanksFirst_LikeReference()
    {
        // Both minority rows have the NaN row (majority) as their only neighbour, so each gets one sample.
        var x = ColumnD(0, 1, 100, 101, 102, double.NaN);
        var y = LabelsD(1, 1, 0, 0, 0, 0);
        var fast = new ADASYN<double>(kNeighbors: 1, seed: 7).Resample(x, y);
        var reference = Reference(() => new ADASYN<double>(kNeighbors: 1, seed: 7).Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(8, fast.Item1.Rows);

        var xf = ColumnF(0f, 1f, 100f, 101f, 102f, float.NaN);
        var yf = LabelsF(1f, 1f, 0f, 0f, 0f, 0f);
        var fastF = new ADASYN<float>(kNeighbors: 1, seed: 7).Resample(xf, yf);
        var referenceF = Reference(() => new ADASYN<float>(kNeighbors: 1, seed: 7).Resample(xf, yf));
        AssertSame(referenceF, fastF);
        Assert.Equal(8, fastF.Item1.Rows);
    }

    [Fact]
    public void BorderlineSMOTE_ZeroDetectionNeighbours_GeneratesNothing()
    {
        var x = ColumnD(0, 1, 2, 100, 101, 102, 103);
        var y = LabelsD(1, 1, 1, 0, 0, 0, 0);
        var fast = new BorderlineSMOTE<double>(mNeighbors: 0, seed: 3).Resample(x, y);
        var reference = Reference(() => new BorderlineSMOTE<double>(mNeighbors: 0, seed: 3).Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(7, fast.Item1.Rows);
    }

    [Fact]
    public void BorderlineSMOTE_NaNDistance_KeepsDangerDecision()
    {
        var x = ColumnD(0, 1, 2, 100, 101, 102, 103, double.NaN);
        var y = LabelsD(1, 1, 1, 0, 0, 0, 0, 0);
        var fast = new BorderlineSMOTE<double>(mNeighbors: 2, kind: BorderlineSMOTEKind.Kind1, seed: 3).Resample(x, y);
        var reference = Reference(() =>
            new BorderlineSMOTE<double>(mNeighbors: 2, kind: BorderlineSMOTEKind.Kind1, seed: 3).Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(10, fast.Item1.Rows);

        var xf = ColumnF(0f, 1f, 2f, 100f, 101f, 102f, 103f, float.NaN);
        var yf = LabelsF(1f, 1f, 1f, 0f, 0f, 0f, 0f, 0f);
        var fastF = new BorderlineSMOTE<float>(mNeighbors: 2, kind: BorderlineSMOTEKind.Kind1, seed: 3).Resample(xf, yf);
        var referenceF = Reference(() =>
            new BorderlineSMOTE<float>(mNeighbors: 2, kind: BorderlineSMOTEKind.Kind1, seed: 3).Resample(xf, yf));
        AssertSame(referenceF, fastF);
        Assert.Equal(10, fastF.Item1.Rows);
    }

    [Fact]
    public void EditedNearestNeighbors_NaNDistance_RemovesBothMajorityRows()
    {
        // The NaN row (minority) is the nearest neighbour of both majority rows, so ENN-All removes them.
        var x = ColumnD(10, 11, double.NaN);
        var y = LabelsD(1, 1, 0);
        var fast = new EditedNearestNeighbors<double>(kNeighbors: 1, kind: ENNKind.All).Resample(x, y);
        var reference = Reference(() => new EditedNearestNeighbors<double>(kNeighbors: 1, kind: ENNKind.All).Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(1, fast.Item1.Rows);
    }

    [Theory]
    [InlineData(NearMissVersion.Version1)]
    [InlineData(NearMissVersion.Version2)]
    [InlineData(NearMissVersion.Version3)]
    public void NearMiss_ZeroNeighbours_MatchesReference(NearMissVersion version)
    {
        var x = ColumnD(0, 1, 2);
        var y = LabelsD(1, 0, 0);
        var fast = new NearMiss<double>(version: version, kNeighbors: 0, seed: 1).Resample(x, y);
        var reference = Reference(() => new NearMiss<double>(version: version, kNeighbors: 0, seed: 1).Resample(x, y));
        AssertSame(reference, fast);
    }

    [Theory]
    [InlineData(NearMissVersion.Version1)]
    [InlineData(NearMissVersion.Version2)]
    [InlineData(NearMissVersion.Version3)]
    public void NearMiss_FloatOverflowingDistances_TieInStableOrder(NearMissVersion version)
    {
        // Both squared gaps overflow float, so both majority rows score infinity and the first (3e19) is kept.
        var x = ColumnF(0f, 3e19f, 2e19f);
        var y = LabelsF(0f, 1f, 1f);
        var fast = new NearMiss<float>(version: version, kNeighbors: 1, seed: 1).Resample(x, y);
        var reference = Reference(() => new NearMiss<float>(version: version, kNeighbors: 1, seed: 1).Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(2, fast.Item1.Rows);
        Assert.Contains(3e19f, new[] { fast.Item1[0, 0], fast.Item1[1, 0] });
    }

    [Fact]
    public void NearMiss_Version3_NaNDistance_RanksLast()
    {
        var x = ColumnD(0, double.NaN, 1);
        var y = LabelsD(0, 1, 1);
        var fast = new NearMiss<double>(version: NearMissVersion.Version3, kNeighbors: 1, seed: 1).Resample(x, y);
        var reference = Reference(() =>
            new NearMiss<double>(version: NearMissVersion.Version3, kNeighbors: 1, seed: 1).Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(2, fast.Item1.Rows);
        Assert.False(double.IsNaN(fast.Item1[0, 0]) || double.IsNaN(fast.Item1[1, 0]));
    }

    [Fact]
    public void Oversampling_NaNLabel_IsNotAClass()
    {
        var x = ColumnD(0, 1, 2, 10, 11, 5);
        var y = LabelsD(0, 0, 0, 1, 1, double.NaN);
        var fastSampler = new SMOTE<double>(kNeighbors: 1, seed: 5);
        var fast = fastSampler.Resample(x, y);
        // Checked against hand-computed counts rather than the taped path, which (unchanged by this PR)
        // generates no synthetic row for NaN-labelled input; the untaped shared helpers give 2 classes and 7 rows.
        var counts = fastSampler.GetStatistics().OriginalClassCounts;
        Assert.Equal(2, counts.Count);
        Assert.False(counts.ContainsKey(double.NaN));
        Assert.Equal(7, fast.Item1.Rows);
    }

    [Fact]
    public void Oversampling_MismatchedLabelCount_Throws()
    {
        var x = ColumnD(0, 1, 2);
        var y = LabelsD(1, 1);
        Assert.Throws<ArgumentException>(() => new SMOTE<double>(seed: 5).Resample(x, y));
        Assert.Throws<ArgumentException>(() => Reference(() => new SMOTE<double>(seed: 5).Resample(x, y)));
    }

    private sealed class ConstantSmote : SMOTE<double>
    {
        public ConstantSmote() : base(kNeighbors: 1, seed: 9) { }

        protected override Vector<double> InterpolateSamples(Vector<double> sample1, Vector<double> sample2)
        {
            var v = new Vector<double>(sample1.Length);
            for (int i = 0; i < v.Length; i++) v[i] = 42.0;
            return v;
        }
    }

    [Fact]
    public void SMOTE_SubclassInterpolationOverride_IsUsedOnCpu()
    {
        var x = ColumnD(0, 1, 10, 11, 12);
        var y = LabelsD(1, 1, 0, 0, 0);
        var fast = new ConstantSmote().Resample(x, y);
        var reference = Reference(() => new ConstantSmote().Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(6, fast.Item1.Rows);
        Assert.Equal(42.0, fast.Item1[5, 0]);
    }

    [Fact]
    public void SMOTE_FloatOverflowingDistances_TieInStableOrder()
    {
        var x = ColumnF(0f, 3e19f, 2e19f, -1f, -2f, -3f, -4f);
        var y = LabelsF(1f, 1f, 1f, 0f, 0f, 0f, 0f);
        for (int seed = 0; seed < 8; seed++)
        {
            int s = seed;
            var fast = new SMOTE<float>(kNeighbors: 1, seed: s).Resample(x, y);
            var reference = Reference(() => new SMOTE<float>(kNeighbors: 1, seed: s).Resample(x, y));
            AssertSame(reference, fast);
        }
    }

    [Fact]
    public void TomekLinks_NaNLabel_RemovesReciprocalUnlabelledRow()
    {
        // Row 3 (NaN label) and minority row 0 are reciprocal nearest neighbours, so row 3 is removed.
        var x = ColumnD(0, 100, 101, 1);
        var y = LabelsD(0, 1, 1, double.NaN);
        var fast = new TomekLinks<double>().Resample(x, y);
        var reference = Reference(() => new TomekLinks<double>().Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(3, fast.Item1.Rows);
        Assert.Equal(new[] { 0.0, 100.0, 101.0 }, new[] { fast.Item1[0, 0], fast.Item1[1, 0], fast.Item1[2, 0] });
    }

    [Fact]
    public void TomekLinks_FloatOverflowingDistance_FindsNoLink()
    {
        // Every squared gap overflows float, so no row has a nearest neighbour below MaxValue: nothing is removed.
        var x = ColumnF(0f, 2e19f, 5e19f);
        var y = LabelsF(0f, 1f, 1f);
        var fast = new TomekLinks<float>().Resample(x, y);
        var reference = Reference(() => new TomekLinks<float>().Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(3, fast.Item1.Rows);
    }

    [Fact]
    public void Undersampling_NaNLabel_IsNotTheMinorityClass()
    {
        var x = ColumnD(5, 0, 1, 2, 3);
        var y = LabelsD(double.NaN, 0, 0, 1, 1);
        var fast = new RandomUnderSampler<double>(seed: 2).Resample(x, y);
        var reference = Reference(() => new RandomUnderSampler<double>(seed: 2).Resample(x, y));
        AssertSame(reference, fast);
        Assert.Equal(4, fast.Item1.Rows);
    }
}
