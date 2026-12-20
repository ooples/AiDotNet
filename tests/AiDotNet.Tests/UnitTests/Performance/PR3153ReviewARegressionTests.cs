using System;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.Discretizers;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.OutlierHandling;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Performance;

/// <summary>
/// Regression tests for PR #3153 review findings (group A: imputers, outlier handling, scalers, discretizers).
/// Every test compares the direct CPU fast path with the reference tensor path (forced by an active
/// <see cref="GradientTape{T}"/>) and/or with a hand-computed expected value.
/// </summary>
public class PR3153ReviewARegressionTests
{
    private static void AssertSame(Matrix<double> expected, Matrix<double> actual, double tol = 1e-12)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            if (double.IsNaN(e[i]))
            {
                Assert.True(double.IsNaN(a[i]), $"Expected NaN at {i}, got {a[i]}");
            }
            else if (double.IsInfinity(e[i]))
            {
                Assert.Equal(e[i], a[i]);
            }
            else
            {
                double diff = Math.Abs(e[i] - a[i]);
                Assert.True(diff <= tol + tol * Math.Abs(e[i]), $"Mismatch at {i}: expected={e[i]}, actual={a[i]}");
            }
        }
    }

    private static void AssertSame(Vector<double>? expected, Vector<double>? actual)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        Assert.Equal(expected!.Length, actual!.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i];
            double a = actual[i];
            if (double.IsNaN(e) || double.IsInfinity(e) || e == 0.0)
            {
                // NaN, infinities and zero must match exactly (double.Equals treats NaN as equal to NaN).
                Assert.True(e.Equals(a), $"Parameter mismatch at {i}: expected={e}, actual={a}");
            }
            else
            {
                Assert.True(Math.Abs(e - a) <= 1e-14 * Math.Abs(e), $"Parameter mismatch at {i}: expected={e}, actual={a}");
            }
        }
    }

    // ---- KNNImputer ----

    [Fact]
    public void KNNImputer_HugeNeighborCount_DoesNotRentUnboundedScratch()
    {
        var fit = new Matrix<double>(new double[,] { { 1.0, 2.0 } });
        var imputer = new KNNImputer<double>(nNeighbors: int.MaxValue);
        imputer.Fit(fit);

        var complete = new Matrix<double>(new double[,] { { 3.0, 4.0 } });
        AssertSame(complete, imputer.Transform(complete));

        var missing = new Matrix<double>(new double[,] { { double.NaN, 4.0 } });
        var outFast = imputer.Transform(missing);
        Assert.Equal(1.0, outFast[0, 0]);
        Assert.Equal(4.0, outFast[0, 1]);
    }

    [Fact]
    public void KNNImputer_LargeNeighborCount_SortedSelection_MatchesReference()
    {
        var rng = new Random(315301);
        var fit = new Matrix<double>(80, 4);
        for (int r = 0; r < fit.Rows; r++)
        {
            for (int c = 0; c < fit.Columns; c++)
            {
                // Small integer values create many distance ties, exercising the lower-row tie rule.
                fit[r, c] = rng.Next(0, 3);
                if (rng.NextDouble() < 0.1) fit[r, c] = double.NaN;
            }
        }

        var query = new Matrix<double>(12, 4);
        for (int r = 0; r < query.Rows; r++)
        {
            for (int c = 0; c < query.Columns; c++)
            {
                query[r, c] = rng.NextDouble() < 0.3 ? double.NaN : rng.Next(0, 3);
            }
        }

        foreach (var weights in new[] { KNNWeights.Uniform, KNNWeights.Distance })
        {
            foreach (int k in new[] { 33, 40, 79, 1000 })
            {
                var fast = new KNNImputer<double>(nNeighbors: k, weights: weights);
                fast.Fit(fit);
                var outFast = fast.Transform(query);

                var tape = new KNNImputer<double>(nNeighbors: k, weights: weights);
                Matrix<double> outTape;
                using (new GradientTape<double>())
                {
                    tape.Fit(fit);
                    outTape = tape.Transform(query);
                }

                AssertSame(outTape, outFast);
            }
        }
    }

    [Fact]
    public void KNNImputer_LargeSharedCoordinates_ReferenceUsesDifferencesNotExpansion()
    {
        double big = Math.Pow(2, 30);
        var fit = new Matrix<double>(new double[,] { { 10.0, big, 2.0 }, { 20.0, big, 1.0 } });
        var query = new Matrix<double>(new double[,] { { double.NaN, big, 0.0 } });

        var fast = new KNNImputer<double>(nNeighbors: 1);
        fast.Fit(fit);
        var outFast = fast.Transform(query);

        var tape = new KNNImputer<double>(nNeighbors: 1);
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape.Fit(fit);
            outTape = tape.Transform(query);
        }

        // Row B is nearer (sqrt(1.5) vs sqrt(6)); the a^2 + b^2 - 2ab expansion cancelled both to 0 and picked A.
        Assert.Equal(20.0, outFast[0, 0]);
        Assert.Equal(20.0, outTape[0, 0]);
    }

    // ---- MissingIndicator ----

    [Fact]
    public void MissingIndicator_FittedIndexBeyondInputWidth_ThrowsManagedError()
    {
        var fit = new Matrix<double>(new double[,] { { 1.0, double.NaN }, { 2.0, 3.0 } });
        var indicator = new MissingIndicator<double>(MissingIndicatorFeatures.All, columnIndices: new[] { 1 });
        indicator.Fit(fit);

        var narrow = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 } });
        Assert.Throws<ArgumentOutOfRangeException>(() => indicator.Transform(narrow));
    }

    // ---- MADClipper ----

    [Fact]
    public void MADClipper_ConstantMaxValueColumn_FiniteMedianZeroMad()
    {
        var data = new Matrix<double>(new double[,] { { double.MaxValue }, { double.MaxValue } });
        var fast = new MADClipper<double>();
        fast.Fit(data);

        var tape = new MADClipper<double>();
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }

        Assert.Equal(double.MaxValue, fast.Medians![0]);
        Assert.Equal(0.0, fast.MADs![0]);
        Assert.Equal(double.MinValue, fast.LowerBounds![0]);
        Assert.Equal(double.MaxValue, fast.UpperBounds![0]);
        AssertSame(tape.Medians, fast.Medians);
        AssertSame(tape.MADs, fast.MADs);
        AssertSame(tape.LowerBounds, fast.LowerBounds);
        AssertSame(tape.UpperBounds, fast.UpperBounds);
    }

    [Fact]
    public void MADClipper_ModifiedZScore_DividesBeforeScaling()
    {
        double eps = double.Epsilon;
        var data = new Matrix<double>(new double[,] { { -eps }, { 0.0 }, { eps } });
        var probe = new Matrix<double>(new double[,] { { eps } });

        var fast = new MADClipper<double>();
        fast.Fit(data);
        var zFast = fast.GetModifiedZScores(probe);

        var tape = new MADClipper<double>();
        Matrix<double> zTape;
        using (new GradientTape<double>())
        {
            tape.Fit(data);
            zTape = tape.GetModifiedZScores(probe);
        }

        Assert.Equal(0.6744897501960817, zFast[0, 0]);
        Assert.Equal(zTape[0, 0], zFast[0, 0]);
    }

    // ---- Linear quantile helpers (OutlierClipper / SimpleImputer share the form) ----

    [Fact]
    public void OutlierClipper_OppositeSignExtremes_FiniteQuantiles()
    {
        var data = new Matrix<double>(new double[,] { { -double.MaxValue }, { double.MaxValue } });
        var fast = new OutlierClipper<double>(25.0, 75.0);
        fast.Fit(data);

        var tape = new OutlierClipper<double>(25.0, 75.0);
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }

        Assert.False(double.IsInfinity(fast.LowerBounds![0]) || double.IsNaN(fast.LowerBounds[0]));
        Assert.False(double.IsInfinity(fast.UpperBounds![0]) || double.IsNaN(fast.UpperBounds[0]));
        AssertSame(tape.LowerBounds, fast.LowerBounds);
        AssertSame(tape.UpperBounds, fast.UpperBounds);
    }

    [Fact]
    public void OutlierClipper_ExactEndpointNextToInfinity_IsNotNaN()
    {
        var data = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 }, { double.PositiveInfinity } });
        var fast = new OutlierClipper<double>(50.0, 99.0);
        fast.Fit(data);

        var tape = new OutlierClipper<double>(50.0, 99.0);
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }

        Assert.Equal(2.0, fast.LowerBounds![0]);
        AssertSame(tape.LowerBounds, fast.LowerBounds);
    }

    [Fact]
    public void SimpleImputer_MedianNextToInfinity_MatchesReference()
    {
        var data = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 }, { double.PositiveInfinity }, { double.NaN } });
        var fast = new SimpleImputer<double>(ImputationStrategy.Median);
        fast.Fit(data);

        var tape = new SimpleImputer<double>(ImputationStrategy.Median);
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }

        Assert.Equal(2.0, fast.Statistics![0]);
        AssertSame(tape.Statistics, fast.Statistics);
    }

    // ---- Duplicate column selections ----

    [Fact]
    public void ThresholdClipper_DuplicateSelection_LeavesOmittedColumnUnchanged()
    {
        var data = new Matrix<double>(new double[,] { { 5.0, 5.0 }, { -5.0, -5.0 } });
        var fast = new ThresholdClipper<double>(-1.0, 1.0, new[] { 0, 0 });
        var outFast = fast.FitTransform(data);

        var tape = new ThresholdClipper<double>(-1.0, 1.0, new[] { 0, 0 });
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            outTape = tape.FitTransform(data);
        }

        var expected = new Matrix<double>(new double[,] { { 1.0, 5.0 }, { -1.0, -5.0 } });
        AssertSame(expected, outFast);
        AssertSame(outTape, outFast);
    }

    [Fact]
    public void Normalizer_DuplicateSelection_NormsOnlySelectedColumns()
    {
        var data = new Matrix<double>(new double[,] { { 3.0, 4.0 } });
        var fast = new Normalizer<double>(NormType.L2, new[] { 0, 0 });
        var outFast = fast.FitTransform(data);

        var tape = new Normalizer<double>(NormType.L2, new[] { 0, 0 });
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            outTape = tape.FitTransform(data);
        }

        var expected = new Matrix<double>(new double[,] { { 1.0, 4.0 } });
        AssertSame(expected, outFast);
        AssertSame(outTape, outFast);
    }

    // ---- All-NaN columns: fitted scale ----

    [Fact]
    public void ZScoreClipper_AllNaNColumn_StoresZeroStandardDeviation()
    {
        var data = new Matrix<double>(new double[,] { { 1.0, double.NaN }, { 2.0, double.NaN }, { 4.0, double.NaN } });
        var fast = new ZScoreClipper<double>();
        fast.Fit(data);

        var tape = new ZScoreClipper<double>();
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }

        Assert.Equal(0.0, fast.StandardDeviations![1]);
        AssertSame(tape.StandardDeviations, fast.StandardDeviations);
        AssertSame(tape.LowerBounds, fast.LowerBounds);
        AssertSame(tape.UpperBounds, fast.UpperBounds);
    }

    [Fact]
    public void StandardScaler_AllNaNColumn_StoresZeroScale()
    {
        var data = new Matrix<double>(new double[,] { { double.NaN }, { double.NaN } });
        var probe = new Matrix<double>(new double[,] { { 2.0 } });

        var fast = new StandardScaler<double>(withMean: false, withStd: true);
        fast.Fit(data);
        var outFast = fast.Transform(probe);

        var tape = new StandardScaler<double>(withMean: false, withStd: true);
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }
        var outTapeFit = tape.Transform(probe);

        Assert.Equal(0.0, fast.StandardDeviation![0]);
        AssertSame(tape.StandardDeviation, fast.StandardDeviation);
        AssertSame(outTapeFit, outFast);
    }

    [Fact]
    public void GlobalContrastScaler_AllNaNColumn_StoresZeroStdDev()
    {
        var data = new Matrix<double>(new double[,] { { 1.0, double.NaN }, { 3.0, double.NaN } });
        var fast = new GlobalContrastScaler<double>();
        fast.Fit(data);

        var tape = new GlobalContrastScaler<double>();
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }

        Assert.Equal(0.0, fast.StdDev![1]);
        AssertSame(tape.StdDev, fast.StdDev);
    }

    // ---- Infinite extrema ----

    [Fact]
    public void MinMaxScaler_InfiniteOnlyColumns_SeedExtremaFromObservations()
    {
        var data = new Matrix<double>(new double[,]
        {
            { double.PositiveInfinity, double.NegativeInfinity },
            { double.PositiveInfinity, double.NegativeInfinity },
        });
        var probe = new Matrix<double>(new double[,] { { 1.0, 1.0 } });

        var fast = new MinMaxScaler<double>();
        fast.Fit(data);
        var outFast = fast.Transform(probe);

        var tape = new MinMaxScaler<double>();
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape.Fit(data);
            outTape = tape.Transform(probe);
        }

        Assert.Equal(double.PositiveInfinity, fast.DataMin![0]);
        Assert.Equal(double.NegativeInfinity, fast.DataMax![1]);
        AssertSame(tape.DataMin, fast.DataMin);
        AssertSame(tape.DataMax, fast.DataMax);
        AssertSame(outTape, outFast);
    }

    [Fact]
    public void LogScaler_PositiveInfinityOnlyColumn_MatchesReference()
    {
        var data = new Matrix<double>(new double[,] { { double.PositiveInfinity, 1.0 }, { double.PositiveInfinity, 5.0 } });
        var probe = new Matrix<double>(new double[,] { { 1.0, 2.0 } });

        var fast = new LogScaler<double>();
        fast.Fit(data);
        var outFast = fast.Transform(probe);

        var tape = new LogScaler<double>();
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape.Fit(data);
            outTape = tape.Transform(probe);
        }

        AssertSame(tape.Shift, fast.Shift);
        AssertSame(outTape, outFast);
    }

    // ---- DecimalScaler ----

    [Fact]
    public void DecimalScaler_MaximumJustBelow1e308_ScalesBy1e308()
    {
        var data = new Matrix<double>(new double[,] { { 9.999999999999567e307 }, { 1.0 } });
        var fast = new DecimalScaler<double>();
        fast.Fit(data);

        Assert.Equal(1e308, fast.Scale![0]);
        var outFast = fast.Transform(data);
        Assert.True(outFast[0, 0] > 0.99 && outFast[0, 0] < 1.0, $"Scaled value {outFast[0, 0]}");
    }

    // ---- Empty input column validation ----

    [Fact]
    public void Scalers_EmptyInputWithInvalidColumnIndex_StillThrow()
    {
        var empty = new Matrix<double>(0, 2);
        Assert.Throws<ArgumentOutOfRangeException>(() => new MinMaxScaler<double>(new[] { 2 }).Fit(empty));
        Assert.Throws<ArgumentOutOfRangeException>(() => new StandardScaler<double>(columnIndices: new[] { 2 }).Fit(empty));
        Assert.Throws<ArgumentOutOfRangeException>(() => new RobustScaler<double>(columnIndices: new[] { 2 }).Fit(empty));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DecimalScaler<double>(new[] { 2 }).Fit(empty));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LogScaler<double>(new[] { 2 }).Fit(empty));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GlobalContrastScaler<double>(new[] { 2 }).Fit(empty));
        Assert.Throws<ArgumentOutOfRangeException>(() => new MaxAbsScaler<double>(new[] { 2 }).Fit(empty));

        // Valid empty input keeps working.
        var ok = new MinMaxScaler<double>(new[] { 1 });
        ok.Fit(empty);
        Assert.Equal(0, ok.Transform(empty).Rows);
    }

    // ---- KBinsDiscretizer inverse ----

    [Fact]
    public void KBinsDiscretizer_InverseOutOfRangeCode_ClampsBeforeCast()
    {
        var data = new Matrix<double>(10, 1);
        for (int i = 0; i < 10; i++) data[i, 0] = i + 1;
        var codes = new Matrix<double>(new double[,] { { double.PositiveInfinity }, { 1e12 }, { -1e12 }, { 1.0 } });

        var fast = new KBinsDiscretizer<double>(nBins: 2, encode: EncodeMode.Ordinal);
        fast.Fit(data);
        var outFast = fast.InverseTransform(codes);

        var tape = new KBinsDiscretizer<double>(nBins: 2, encode: EncodeMode.Ordinal);
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape.Fit(data);
            outTape = tape.InverseTransform(codes);
        }

        // +Infinity and 1e12 select the last bin, like code 1.
        Assert.Equal(outFast[3, 0], outFast[0, 0]);
        Assert.Equal(outFast[3, 0], outFast[1, 0]);
        AssertSame(outTape, outFast);
    }

    [Fact]
    public void KBinsDiscretizer_InverseWithShortenedEdges_FollowsReferencePath()
    {
        var data = new Matrix<double>(12, 1);
        for (int i = 0; i < 12; i++) data[i, 0] = i;
        var codes = new Matrix<double>(new double[,] { { 3.0 }, { 0.0 } });

        var fast = new KBinsDiscretizer<double>(nBins: 4, encode: EncodeMode.Ordinal);
        fast.Fit(data);
        fast.BinEdges![0] = new[] { 0.0, 1.0 };

        var tape = new KBinsDiscretizer<double>(nBins: 4, encode: EncodeMode.Ordinal);
        using (new GradientTape<double>())
        {
            tape.Fit(data);
        }
        tape.BinEdges![0] = new[] { 0.0, 1.0 };

        Matrix<double>? outTape = null;
        Exception? tapeError;
        using (new GradientTape<double>())
        {
            tapeError = Record.Exception(() => outTape = tape.InverseTransform(codes));
        }

        Matrix<double>? outFast = null;
        var fastError = Record.Exception(() => outFast = fast.InverseTransform(codes));

        Assert.Equal(tapeError?.GetType(), fastError?.GetType());
        if (tapeError is null)
        {
            AssertSame(outTape!, outFast!);
        }
    }
}
