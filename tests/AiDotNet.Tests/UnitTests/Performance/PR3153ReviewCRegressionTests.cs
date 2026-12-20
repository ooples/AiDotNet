using System;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Classification;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Distance;
using AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Relief;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Performance;

/// <summary>
/// Regressions for PR 3153 review group C: the direct-CPU fast paths of the filter feature selectors must give the
/// same scores, bins, p-values and selections as the generic tensor (reference) path, which runs under a gradient tape.
/// </summary>
public class PR3153ReviewCRegressionTests
{
    private static Matrix<double> MatD(double[,] values)
    {
        var m = new Matrix<double>(values.GetLength(0), values.GetLength(1));
        for (int i = 0; i < values.GetLength(0); i++)
            for (int j = 0; j < values.GetLength(1); j++)
                m[i, j] = values[i, j];
        return m;
    }

    private static Matrix<float> MatF(float[,] values)
    {
        var m = new Matrix<float>(values.GetLength(0), values.GetLength(1));
        for (int i = 0; i < values.GetLength(0); i++)
            for (int j = 0; j < values.GetLength(1); j++)
                m[i, j] = values[i, j];
        return m;
    }

    private static Vector<double> VecD(params double[] values)
    {
        var v = new Vector<double>(values.Length);
        for (int i = 0; i < values.Length; i++) v[i] = values[i];
        return v;
    }

    private static Vector<float> VecF(params float[] values)
    {
        var v = new Vector<float>(values.Length);
        for (int i = 0; i < values.Length; i++) v[i] = values[i];
        return v;
    }

    private static void AssertSameVector(Vector<double> expected, Vector<double> actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (double.IsNaN(expected[i]))
                Assert.True(double.IsNaN(actual[i]), $"[{i}] expected NaN, got {actual[i]}");
            else
                Assert.True(Math.Abs(expected[i] - actual[i]) <= tol, $"[{i}] expected {expected[i]}, got {actual[i]}");
        }
    }

    private static void AssertSameVector(Vector<float> expected, Vector<float> actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (float.IsNaN(expected[i]))
                Assert.True(float.IsNaN(actual[i]), $"[{i}] expected NaN, got {actual[i]}");
            else
                Assert.True(Math.Abs(expected[i] - actual[i]) <= tol, $"[{i}] expected {expected[i]}, got {actual[i]}");
        }
    }

    // #34: a value on a bin edge stays in the upper bin ((x - min) / range * (bins - 1), not times a rounded reciprocal)
    [Fact]
    public void ChiSquare_BinEdge_MatchesReferenceAndHandValue()
    {
        var x = MatD(new double[,] { { 0 }, { 49 } });
        var y = VecD(0, 1);

        var fast = new ChiSquare<double>(nFeaturesToSelect: 1, nBins: 2);
        fast.Fit(x, y);

        var reference = new ChiSquare<double>(nFeaturesToSelect: 1, nBins: 2);
        using (new GradientTape<double>())
            reference.Fit(x, y);

        // two occupied bins, one sample each, perfectly separated: chi2 = 4 * (0.5^2 / 0.5) = 2
        Assert.Equal(2.0, fast.ChiSquareScores![0], 12);
        AssertSameVector(reference.ChiSquareScores!, fast.ChiSquareScores!, 1e-12);
    }

    // #35: n_bin * n_class must not overflow int before dividing by n
    [Fact]
    public void ChiSquare_LargeConstantColumn_ScoreIsZero()
    {
        const int n = 100000;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = 3.0;
            y[i] = i < n / 2 ? 0.0 : 1.0;
        }

        var fast = new ChiSquare<double>(nFeaturesToSelect: 1, nBins: 2);
        fast.Fit(x, y);

        Assert.Equal(0.0, fast.ChiSquareScores![0], 12);
    }

    // #34 (InformationGain sibling): equal-width bins use the reference division and truncation
    [Fact]
    public void InformationGain_BinEdges_MatchReference()
    {
        double a = 37.0 / 3.0;
        var x = MatD(new double[,] { { 0, 1 }, { a, 2 }, { 2 * a, 3 }, { 37, 4 }, { a, 5 }, { 0, 6 } });
        var y = VecD(0, 1, 1, 0, 1, 0);

        var fast = new AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.InformationGain<double>(nFeaturesToSelect: 1, nBins: 3);
        fast.Fit(x, y);

        var reference = new AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.InformationGain<double>(nFeaturesToSelect: 1, nBins: 3);
        using (new GradientTape<double>())
            reference.Fit(x, y);

        AssertSameVector(reference.InformationGains!, fast.InformationGains!, 1e-12);
        Assert.Equal(reference.SelectedIndices, fast.SelectedIndices);
    }

    // #37: float bins are formed in float arithmetic, as the tensor path does
    [Fact]
    public void MutualInfoClassification_FloatBinBoundary_MatchesReference()
    {
        var x = MatF(new float[,] { { -16777216f, 0f }, { 0f, 0f }, { 1f, 1f } });
        var y = VecF(0f, 0f, 1f);

        var fast = new MutualInfoClassification<float>(nFeaturesToSelect: 1, nBins: 2);
        fast.Fit(x, y);

        var reference = new MutualInfoClassification<float>(nFeaturesToSelect: 1, nBins: 2);
        using (new GradientTape<float>())
            reference.Fit(x, y);

        Assert.Equal(new[] { 1 }, reference.SelectedIndices);
        Assert.Equal(reference.SelectedIndices, fast.SelectedIndices);
    }

    // #48: a sample count whose square overflows int is rejected before any pairwise work
    [Fact]
    public void DistanceCorrelation_SquareOverflow_ThrowsArgumentException()
    {
        const int n = 65536;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        var selector = new AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.DistanceCorrelation<double>(nFeaturesToSelect: 1);

        Assert.Throws<ArgumentException>(() => selector.Fit(x, y));
    }

    // #40: differences below 1e-10 are Kendall ties, as in the reference PairSigns
    [Fact]
    public void KendallCorrelation_NearTie_MatchesReference()
    {
        var x = MatD(new double[,] { { 0, 0 }, { 5e-11, 1 } });
        var y = VecD(0, 1);

        var fast = new KendallCorrelation<double>(nFeaturesToSelect: 1);
        fast.Fit(x, y);

        var reference = new KendallCorrelation<double>(nFeaturesToSelect: 1);
        using (new GradientTape<double>())
            reference.Fit(x, y);

        Assert.Equal(new[] { 1 }, fast.SelectedIndices);
        AssertSameVector(reference.TauScores!, fast.TauScores!, 1e-12);
        Assert.Equal(reference.SelectedIndices, fast.SelectedIndices);
    }

    // #44: average ranks use the reference tolerance bounds
    [Fact]
    public void SpearmanCorrelation_NearTie_MatchesReference()
    {
        var x = MatD(new double[,] { { 0, 0 }, { 5e-11, 1 }, { 1, 2 } });
        var y = VecD(0, 1, 2);

        var fast = new AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.SpearmanCorrelation<double>(nFeaturesToSelect: 1);
        fast.Fit(x, y);

        var reference = new AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.SpearmanCorrelation<double>(nFeaturesToSelect: 1);
        using (new GradientTape<double>())
            reference.Fit(x, y);

        Assert.Equal(new[] { 1 }, fast.SelectedIndices);
        AssertSameVector(reference.CorrelationScores!, fast.CorrelationScores!, 1e-12);
    }

    // #43 / #50 / #58 / #61: ranking uses the published float scores (ties at float precision keep the lower index)
    [Fact]
    public void FastPathRanking_FloatTies_KeepLowerIndex()
    {
        var scores = new[] { 0.25, 0.25000001490116075 };
        Assert.Equal(new[] { 1 }, FilterFastPathOps.TopKIndicesSorted<double>(scores, 2, 1));
        Assert.Equal(new[] { 0 }, FilterFastPathOps.TopKIndicesSorted<float>(scores, 2, 1));

        var pValues = new[] { 1e-50, 1e-60 };
        Assert.Equal(new[] { 1 }, FilterFastPathOps.BottomKIndicesSorted<double>(pValues, 2, 1));
        Assert.Equal(new[] { 0 }, FilterFastPathOps.BottomKIndicesSorted<float>(pValues, 2, 1));
    }

    // #57 / #60: NaN ranks after every number, for scores (descending) and p-values (ascending)
    [Fact]
    public void FastPathRanking_NaN_RanksLast()
    {
        var values = new[] { double.NaN, 1.0 };
        Assert.Equal(new[] { 1 }, FilterFastPathOps.TopKIndicesSorted<double>(values, 2, 1));
        Assert.Equal(new[] { 1 }, FilterFastPathOps.BottomKIndicesSorted<double>(values, 2, 1));
    }

    // #60: a NaN Welch p-value (overflowing variance) is never selected ahead of a numeric one
    [Fact]
    public void WelchTTest_NaNPValue_RankedLast_MatchesReference()
    {
        var x = MatD(new double[,] { { 1e100, -1 }, { -1e100, 1 }, { 0, -1 }, { 0, 1 } });
        var y = VecD(0, 0, 1, 1);

        var fast = new WelchTTest<double>(nFeaturesToSelect: 1);
        fast.Fit(x, y);

        var reference = new WelchTTest<double>(nFeaturesToSelect: 1);
        using (new GradientTape<double>())
            reference.Fit(x, y);

        Assert.Equal(reference.SelectedIndices, fast.SelectedIndices);
        AssertSameVector(reference.PValues!, fast.PValues!, 1e-12);
    }

    // #57: a NaN Student t p-value (overflowing mean) is never selected ahead of p = 1
    [Fact]
    public void StudentTTest_NaNPValue_RankedLast()
    {
        var x = MatD(new double[,] { { 1e308, -1 }, { 1e308, 1 }, { 0, -1 }, { 0, 1 } });
        var y = VecD(0, 0, 1, 1);

        var fast = new StudentTTest<double>(nFeaturesToSelect: 1);
        fast.Fit(x, y);

        // column 0: the group mean overflows, t = inf / inf = NaN, so p = NaN; column 1 has t = 0, p = 1
        Assert.True(double.IsNaN(fast.PValues![0]), $"p0 = {fast.PValues![0]}");
        Assert.Equal(1.0, fast.PValues![1], 12);
        Assert.Equal(new[] { 1 }, fast.SelectedIndices);
    }

    // #56 / #59: a small nonzero t whose x rounds to 1 still gets the beta complement (p below 1)
    [Fact]
    public void StudentAndWelch_SmallT_UseBetaComplement_MatchReference()
    {
        double e = Math.Pow(2, -30);
        var x = MatD(new double[,] { { -1, -1 }, { 1, 1 }, { -1, -1 + e }, { 1, 1 + e } });
        var y = VecD(0, 0, 1, 1);

        var student = new StudentTTest<double>(nFeaturesToSelect: 1);
        student.Fit(x, y);
        var studentRef = new StudentTTest<double>(nFeaturesToSelect: 1);
        using (new GradientTape<double>())
            studentRef.Fit(x, y);

        Assert.True(student.PValues![1] < 1.0, $"p = {student.PValues![1]}");
        AssertSameVector(studentRef.PValues!, student.PValues!, 1e-15);
        Assert.Equal(studentRef.SelectedIndices, student.SelectedIndices);

        var welch = new WelchTTest<double>(nFeaturesToSelect: 1);
        welch.Fit(x, y);
        var welchRef = new WelchTTest<double>(nFeaturesToSelect: 1);
        using (new GradientTape<double>())
            welchRef.Fit(x, y);

        Assert.True(welch.PValues![1] < 1.0, $"p = {welch.PValues![1]}");
        AssertSameVector(welchRef.PValues!, welch.PValues!, 1e-15);
        Assert.Equal(welchRef.SelectedIndices, welch.SelectedIndices);
    }

    // #52 / #53 / #54: a double column whose range overflows is halved before scaling instead of turning into NaN
    [Fact]
    public void ReliefFamily_OverflowingRange_MatchesReference()
    {
        var x = MatD(new double[,] { { -1e308, 0 }, { 1e308, 0 } });
        var y = VecD(0, 1);

        var surf = new SURF<double>(nFeaturesToSelect: 1, distanceThreshold: 1.0);
        surf.Fit(x, y);
        var surfRef = new SURF<double>(nFeaturesToSelect: 1, distanceThreshold: 1.0);
        using (new GradientTape<double>())
            surfRef.Fit(x, y);
        Assert.False(double.IsNaN(surf.FeatureWeights![0]));
        AssertSameVector(surfRef.FeatureWeights!, surf.FeatureWeights!, 1e-12);

        var multi = new MultiSURF<double>(nFeaturesToSelect: 1);
        multi.Fit(x, y);
        var multiRef = new MultiSURF<double>(nFeaturesToSelect: 1);
        using (new GradientTape<double>())
            multiRef.Fit(x, y);
        Assert.False(double.IsNaN(multi.FeatureWeights![0]));
        AssertSameVector(multiRef.FeatureWeights!, multi.FeatureWeights!, 1e-12);

        // Halving leaves the scaled column [0, 1], so both overflowing inputs must score exactly like the plain [0, 1]
        var plain = new RReliefF<double>(nFeaturesToSelect: 1, randomState: 3);
        plain.Fit(MatD(new double[,] { { 0 }, { 1 } }), VecD(0, 1));
        var rrelief = new RReliefF<double>(nFeaturesToSelect: 1, randomState: 3);
        rrelief.Fit(MatD(new double[,] { { -1e308 }, { 1e308 } }), VecD(0, 1));
        var rreliefTarget = new RReliefF<double>(nFeaturesToSelect: 1, randomState: 3);
        rreliefTarget.Fit(MatD(new double[,] { { 0 }, { 1 } }), VecD(-1e308, 1e308));
        Assert.False(double.IsNaN(rrelief.FeatureWeights![0]));
        Assert.False(double.IsNaN(rreliefTarget.FeatureWeights![0]));
        Assert.Equal(plain.FeatureWeights![0], rrelief.FeatureWeights![0]);
        Assert.Equal(plain.FeatureWeights![0], rreliefTarget.FeatureWeights![0]);
    }

    // #55: the float threshold is formed in float, so a factor that rounds to 1 keeps the boundary peer
    [Fact]
    public void SURF_FloatThresholdBoundary_MatchesReference()
    {
        var x = MatF(new float[,] { { 0f }, { 1f } });
        var y = VecF(0f, 1f);
        double factor = 1.0 - Math.Pow(2, -26);

        var fast = new SURF<float>(nFeaturesToSelect: 1, distanceThreshold: factor);
        fast.Fit(x, y);
        var reference = new SURF<float>(nFeaturesToSelect: 1, distanceThreshold: factor);
        using (new GradientTape<float>())
            reference.Fit(x, y);

        Assert.Equal(1f, fast.FeatureWeights![0], 6);
        AssertSameVector(reference.FeatureWeights!, fast.FeatureWeights!, 1e-6f);
    }

    // #51: the bounded-heap path for a large neighbour count keeps the reference neighbour set and weights
    [Fact]
    public void ReliefF_LargeNeighbourCount_MatchesReference()
    {
        var rng = new Random(11);
        const int n = 40;
        var x = new Matrix<double>(n, 3);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            y[i] = i % 2;
            x[i, 0] = i;
            x[i, 1] = y[i] + rng.NextDouble() * 0.2;
            x[i, 2] = rng.NextDouble();
        }

        var fast = new AiDotNet.Preprocessing.FeatureSelection.Filter.Distance.ReliefF<double>(nFeaturesToSelect: 2, nNeighbors: n - 1, randomState: 7);
        fast.Fit(x, y);
        var reference = new AiDotNet.Preprocessing.FeatureSelection.Filter.Distance.ReliefF<double>(nFeaturesToSelect: 2, nNeighbors: n - 1, randomState: 7);
        using (new GradientTape<double>())
            reference.Fit(x, y);

        AssertSameVector(reference.FeatureWeights!, fast.FeatureWeights!, 1e-9);
        Assert.Equal(reference.SelectedIndices, fast.SelectedIndices);
    }

    // #38 / #41: a fitted column index outside a narrower input is rejected instead of reading another row
    [Fact]
    public void Transform_NarrowerInput_ThrowsInsteadOfReadingAnotherRow()
    {
        var x = MatD(new double[,] { { 0, 1, 5 }, { 1, 0, 6 }, { 2, 1, 9 }, { 3, 0, 1 } });
        var y = VecD(0, 1, 0, 1);
        var narrow = MatD(new double[,] { { 0, 1 }, { 1, 0 }, { 2, 1 }, { 3, 0 } });

        var chi = new ChiSquare<double>(nFeaturesToSelect: 3, nBins: 2);
        chi.Fit(x, y);
        Assert.ThrowsAny<ArgumentException>(() => chi.Transform(narrow));

        var ig = new AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.InformationGain<double>(nFeaturesToSelect: 3, nBins: 2);
        ig.Fit(x, y);
        Assert.ThrowsAny<ArgumentException>(() => ig.Transform(narrow));
    }
}
