using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.FeatureSelectors;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.ImbalancedLearning;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave8HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave8HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static long GetThreadAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return 0;
#endif
    }

    private static (double MedianMs, long AllocBytes) Measure(Action action, int warmup = 2, int runs = 7)
    {
        for (int i = 0; i < warmup; i++)
        {
            action();
        }

        var times = new double[runs];
        var allocs = new long[runs];
        double tickToMs = 1000.0 / Stopwatch.Frequency;
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = GetThreadAllocatedBytes();
            long start = Stopwatch.GetTimestamp();
            action();
            long elapsed = Stopwatch.GetTimestamp() - start;
            long allocAfter = GetThreadAllocatedBytes();
            times[i] = elapsed * tickToMs;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        return (times[runs / 2], allocs[runs / 2]);
    }

    // -------------------------------------------------------------------------
    // 1. WeightFunctionHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void WeightFunctionHelper_DoubleAndFloat_ParityAndEdgeCases()
    {
        var residualsD = new Vector<double>(new[] { -3.0, -1.345, -0.5, 0.5, 1.345, 2.5, double.NaN });
        double kHuber = 1.345;
        var huber = WeightFunctionHelper<double>.CalculateWeights(residualsD, WeightFunction.Huber, kHuber);
        Assert.Equal(kHuber / 3.0, huber[0], 12);
        Assert.Equal(1.0, huber[1], 12);
        Assert.Equal(1.0, huber[2], 12);
        Assert.Equal(1.0, huber[3], 12);
        Assert.Equal(1.0, huber[4], 12);
        Assert.Equal(kHuber / 2.5, huber[5], 12);
        Assert.True(double.IsNaN(huber[6]));

        double kBisq = 4.685;
        var residualsB = new Vector<double>(new[] { -5.0, -4.685, -1.2, 0.0, 2.0, 6.0, double.NaN });
        var bisq = WeightFunctionHelper<double>.CalculateWeights(residualsB, WeightFunction.Bisquare, kBisq);
        Assert.Equal(0.0, bisq[0], 12);
        Assert.Equal(0.0, bisq[1], 12);
        double u2 = -1.2 / kBisq;
        Assert.Equal((1.0 - u2 * u2) * (1.0 - u2 * u2), bisq[2], 12);
        Assert.Equal(1.0, bisq[3], 12);
        double u4 = 2.0 / kBisq;
        Assert.Equal((1.0 - u4 * u4) * (1.0 - u4 * u4), bisq[4], 12);
        Assert.Equal(0.0, bisq[5], 12);
        Assert.Equal(0.0, bisq[6], 12);

        double kAnd = 1.339;
        var residualsA = new Vector<double>(new[] { -5.0, -1.0, 0.5, 2.0, 5.0, double.NaN });
        var andrews = WeightFunctionHelper<double>.CalculateWeights(residualsA, WeightFunction.Andrews, kAnd);
        Assert.Equal(0.0, andrews[0], 12);
        Assert.Equal(Math.Sin(-1.0 / kAnd) / (-1.0 / kAnd), andrews[1], 12);
        Assert.Equal(Math.Sin(0.5 / kAnd) / (0.5 / kAnd), andrews[2], 12);
        Assert.Equal(Math.Sin(2.0 / kAnd) / (2.0 / kAnd), andrews[3], 12);
        Assert.Equal(0.0, andrews[4], 12);
        Assert.Equal(0.0, andrews[5], 12);

        var residualsF = new Vector<float>(new[] { -3.0f, -0.5f, 1.0f, 5.0f, float.NaN });
        var huberF = WeightFunctionHelper<float>.CalculateWeights(residualsF, WeightFunction.Huber, kHuber);
        var bisqF = WeightFunctionHelper<float>.CalculateWeights(residualsF, WeightFunction.Bisquare, kBisq);
        var andF = WeightFunctionHelper<float>.CalculateWeights(residualsF, WeightFunction.Andrews, kAnd);
        Assert.Equal((float)kHuber / 3.0f, huberF[0], 5);
        Assert.Equal(1.0f, huberF[1], 5);
        Assert.True(float.IsNaN(huberF[4]));
        Assert.Equal(0.0f, bisqF[3], 5);
        Assert.Equal(0.0f, bisqF[4], 5);
        Assert.Equal(0.0f, andF[3], 5);
        Assert.Equal(0.0f, andF[4], 5);
    }

    // -------------------------------------------------------------------------
    // 2. RegressionHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void RegressionHelper_CenterAndScale_ParityAndEdgeCases()
    {
        // Includes a constant column (col 1) and normal columns (col 0, col 2)
        var x = new Matrix<double>(4, 3);
        x[0, 0] = 1.0; x[0, 1] = 5.0; x[0, 2] = -2.0;
        x[1, 0] = 2.0; x[1, 1] = 5.0; x[1, 2] = 0.0;
        x[2, 0] = 3.0; x[2, 1] = 5.0; x[2, 2] = 2.0;
        x[3, 0] = 4.0; x[3, 1] = 5.0; x[3, 2] = 4.0;
        var y = new Vector<double>(new[] { 10.0, 20.0, 30.0, 40.0 });

        var (xScaled, yScaled, xMean, xStd, yMean, yStd) = RegressionHelper<double>.CenterAndScale(x, y);
        Assert.Equal(2.5, xMean[0], 12);
        Assert.Equal(5.0, xMean[1], 12);
        Assert.Equal(1.0, xMean[2], 12);
        Assert.Equal(Math.Sqrt(5.0 / 3.0), xStd[0], 12);
        Assert.Equal(1.0, xStd[1], 12); // constant column keeps unit scale
        Assert.Equal(Math.Sqrt(20.0 / 3.0), xStd[2], 12);
        Assert.Equal(25.0, yMean, 12);
        Assert.Equal(Math.Sqrt(500.0 / 3.0), yStd, 12);

        for (int i = 0; i < 4; i++)
        {
            Assert.Equal((x[i, 0] - xMean[0]) / xStd[0], xScaled[i, 0], 12);
            Assert.Equal(0.0, xScaled[i, 1], 12);
            Assert.Equal((y[i] - yMean) / yStd, yScaled[i], 12);
        }

        // Independent expected values (hand-computed means / sample stds, not the returned statistics).
        double sx0 = Math.Sqrt(5.0 / 3.0);
        double sx2 = Math.Sqrt(20.0 / 3.0);
        double sy = Math.Sqrt(500.0 / 3.0);
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal((x[i, 0] - 2.5) / sx0, xScaled[i, 0], 12);
            Assert.Equal((x[i, 2] - 1.0) / sx2, xScaled[i, 2], 12);
            Assert.Equal((y[i] - 25.0) / sy, yScaled[i], 12);
        }

        // Single row: std falls back to 1
        var x1 = new Matrix<double>(1, 2);
        x1[0, 0] = 3.0; x1[0, 1] = 7.0;
        var y1 = new Vector<double>(new[] { 42.0 });
        var r1 = RegressionHelper<double>.CenterAndScale(x1, y1);
        Assert.Equal(1.0, r1.xStd[0], 12);
        Assert.Equal(1.0, r1.yStd, 12);
        Assert.Equal(0.0, r1.xScaled[0, 0], 12);
        Assert.Equal(0.0, r1.yScaled[0], 12);

        // Non-finite column reports lowest index
        var xBad = new Matrix<double>(3, 3);
        xBad[0, 0] = 1.0; xBad[1, 0] = 2.0; xBad[2, 0] = 3.0;
        xBad[0, 1] = double.NaN; xBad[1, 1] = 2.0; xBad[2, 1] = 3.0;
        xBad[0, 2] = double.PositiveInfinity; xBad[1, 2] = 2.0; xBad[2, 2] = 3.0;
        var ex = Assert.Throws<ArgumentException>(() =>
            RegressionHelper<double>.CenterAndScale(xBad, new Vector<double>(new[] { 1.0, 2.0, 3.0 })));
        Assert.Contains("Feature 1", ex.Message);

        // Float parity
        var xF = new Matrix<float>(4, 2);
        xF[0, 0] = 1f; xF[0, 1] = 2f;
        xF[1, 0] = 3f; xF[1, 1] = 2f;
        xF[2, 0] = 5f; xF[2, 1] = 2f;
        xF[3, 0] = 7f; xF[3, 1] = 2f;
        var yF = new Vector<float>(new[] { 2f, 2f, 2f, 2f });
        var rF = RegressionHelper<float>.CenterAndScale(xF, yF);
        Assert.Equal(4f, rF.xMean[0], 4);
        Assert.Equal(1f, rF.xStd[1], 4);
        Assert.Equal(1f, rF.yStd, 4);
        float sF = (float)Math.Sqrt(20.0 / 3.0); // sample std of [1, 3, 5, 7] and of [2, 4, 6, 8]
        Assert.Equal(sF, rF.xStd[0], 4);
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal((xF[i, 0] - 4f) / sF, rF.xScaled[i, 0], 4);
            Assert.Equal(0f, rF.xScaled[i, 1], 4); // constant feature column
            Assert.Equal(0f, rF.yScaled[i], 4);    // constant target with unit scale
        }

        // Non-constant float target
        var yF2 = new Vector<float>(new[] { 2f, 4f, 6f, 8f });
        var rF2 = RegressionHelper<float>.CenterAndScale(xF, yF2);
        Assert.Equal(5f, rF2.yMean, 4);
        Assert.Equal(sF, rF2.yStd, 4);
        float[] expectedYF2 = { -3f / sF, -1f / sF, 1f / sF, 3f / sF };
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal((xF[i, 0] - 4f) / sF, rF2.xScaled[i, 0], 4);
            Assert.Equal(0f, rF2.xScaled[i, 1], 4);
            Assert.Equal(expectedYF2[i], rF2.yScaled[i], 4);
        }
    }

    // -------------------------------------------------------------------------
    // 3. TimeSeriesHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void TimeSeriesHelper_DoubleAndFloat_ParityAndEdgeCases()
    {
        var y = new Vector<double>(new[] { 10.0, 13.0, 15.0, 19.0, 26.0, 30.0 });
        var d0 = TimeSeriesHelper<double>.DifferenceSeries(y, 0);
        Assert.Equal(y.Length, d0.Length);
        Assert.Equal(new[] { 10.0, 13.0, 15.0, 19.0, 26.0, 30.0 }, d0.ToArray());
        var d1 = TimeSeriesHelper<double>.DifferenceSeries(y, 1);
        Assert.Equal(new[] { 3.0, 2.0, 4.0, 7.0, 4.0 }, d1.ToArray());
        var d2 = TimeSeriesHelper<double>.DifferenceSeries(y, 2);
        Assert.Equal(new[] { -1.0, 2.0, 3.0, -3.0 }, d2.ToArray());

        var ar = new Vector<double>(new[] { 0.5, -0.25 });
        var res = TimeSeriesHelper<double>.CalculateARResiduals(y, ar);
        Assert.Equal(4, res.Length);
        Assert.Equal(15.0 - (0.5 * 13.0 - 0.25 * 10.0), res[0], 12);
        Assert.Equal(19.0 - (0.5 * 15.0 - 0.25 * 13.0), res[1], 12);
        Assert.Equal(26.0 - (0.5 * 19.0 - 0.25 * 15.0), res[2], 12);
        Assert.Equal(30.0 - (0.5 * 26.0 - 0.25 * 19.0), res[3], 12);

        var acf = TimeSeriesHelper<double>.CalculateMultipleAutoCorrelation(y, 3);
        Assert.Equal(1.0, acf[0], 12);
        for (int lag = 1; lag <= 3; lag++)
        {
            double single = TimeSeriesHelper<double>.CalculateAutoCorrelation(y, lag);
            Assert.Equal(single, acf[lag], 12);
        }

        // Independent reference: the src ACF is the uncentred ratio
        // sum_{i<n-lag} y[i] * y[i+lag] / sum_{i<n-lag} y[i]^2.
        Assert.Equal(1884.0 / 1531.0, acf[1], 12);
        Assert.Equal(1884.0 / 1531.0, TimeSeriesHelper<double>.CalculateAutoCorrelation(y, 1), 12);
        var yArr = y.ToArray();
        for (int lag = 1; lag <= 3; lag++)
        {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < yArr.Length - lag; i++)
            {
                num += yArr[i] * yArr[i + lag];
                den += yArr[i] * yArr[i];
            }
            Assert.Equal(num / den, acf[lag], 12);
            Assert.Equal(num / den, TimeSeriesHelper<double>.CalculateAutoCorrelation(y, lag), 12);
        }

        // Zero series autocorrelation
        Assert.Equal(0.0, TimeSeriesHelper<double>.CalculateAutoCorrelation(new Vector<double>(5), 1), 12);

        // MA estimation & AR estimation smoke
        var ma = TimeSeriesHelper<double>.EstimateMACoefficients(y, 2);
        Assert.Equal(2, ma.Length);
        Assert.True(Math.Abs(ma[0]) + Math.Abs(ma[1]) <= 0.99);

        var rng = new Random(7);
        var series = new double[200];
        for (int i = 0; i < series.Length; i++) series[i] = rng.NextDouble() * 2.0 - 1.0;
        var est = TimeSeriesHelper<double>.EstimateARCoefficients(new Vector<double>(series), 3, MatrixDecompositionType.Qr);
        Assert.Equal(3, est.Length);

        // Exact AR(1): least squares of [4, 2, 1] on [8, 4, 2] gives 42 / 84 = 0.5.
        var ar1 = TimeSeriesHelper<double>.EstimateARCoefficients(
            new Vector<double>(new[] { 8.0, 4.0, 2.0, 1.0 }), 1, MatrixDecompositionType.Qr);
        Assert.Equal(1, ar1.Length);
        Assert.Equal(0.5, ar1[0], 10);

        // Exact MA: lag-1 ACF of [1, 0, 0.5, 0] is 0 / 1.25 = 0, lag-2 is 0.5 / 1 = 0.5 (sum < 0.99, no rescale).
        var maExact = TimeSeriesHelper<double>.EstimateMACoefficients(new Vector<double>(new[] { 1.0, 0.0, 0.5, 0.0 }), 2);
        Assert.Equal(2, maExact.Length);
        Assert.Equal(0.0, maExact[0], 12);
        Assert.Equal(0.5, maExact[1], 12);

        // Float parity
        var yF = new Vector<float>(new[] { 10f, 13f, 15f, 19f, 26f });
        var d2F = TimeSeriesHelper<float>.DifferenceSeries(yF, 2);
        Assert.Equal(-1f, d2F[0], 5);
        Assert.Equal(2f, d2F[1], 5);
        Assert.Equal(3f, d2F[2], 5);
    }

    // -------------------------------------------------------------------------
    // 4. FeatureSelectorHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void FeatureSelectorHelper_MatrixAndTensor_Parity()
    {
        var m = new Matrix<double>(3, 4);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                m[i, j] = i * 10 + j;

        var cols = new List<int> { 3, 0, 2 };
        var sub = FeatureSelectorHelper<double, Matrix<double>>.CreateFeatureSubset(m, cols);
        var filt = FeatureSelectorHelper<double, Matrix<double>>.CreateFilteredData(m, cols);
        Assert.Equal(3, sub.Rows);
        Assert.Equal(3, sub.Columns);
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < cols.Count; j++)
            {
                Assert.Equal(m[i, cols[j]], sub[i, j], 12);
                Assert.Equal(m[i, cols[j]], filt[i, j], 12);
            }
        }

        // Empty rows
        var emptyM = new Matrix<double>(0, 4);
        var emptyFilt = FeatureSelectorHelper<double, Matrix<double>>.CreateFilteredData(emptyM, cols);
        Assert.Equal(0, emptyFilt.Rows);
        Assert.Equal(3, emptyFilt.Columns);

        // Rank-3 tensor extraction (Mean, Max, Flatten, WeightedSum)
        var t3 = new Tensor<double>(new[] { 2, 3, 4 });
        for (int s = 0; s < 2; s++)
            for (int f = 0; f < 3; f++)
                for (int k = 0; k < 4; k++)
                    t3[s, f, k] = s * 100 + f * 10 + k;

        var meanV = FeatureSelectorHelper<double, Tensor<double>>.ExtractFeatureVector(
            t3, 1, 2, FeatureExtractionStrategy.Mean, new Dictionary<int, double>());
        Assert.Equal(11.5, meanV[0], 12);
        Assert.Equal(111.5, meanV[1], 12);

        var maxV = FeatureSelectorHelper<double, Tensor<double>>.ExtractFeatureVector(
            t3, 1, 2, FeatureExtractionStrategy.Max, new Dictionary<int, double>());
        Assert.Equal(13.0, maxV[0], 12);
        Assert.Equal(113.0, maxV[1], 12);

        var flatV = FeatureSelectorHelper<double, Tensor<double>>.ExtractFeatureVector(
            t3, 1, 2, FeatureExtractionStrategy.Flatten, new Dictionary<int, double>());
        Assert.Equal(10.0, flatV[0], 12);
        Assert.Equal(110.0, flatV[1], 12);

        var weights = new Dictionary<int, double> { [0] = 2.0, [2] = 0.5 };
        var wsV = FeatureSelectorHelper<double, Tensor<double>>.ExtractFeatureVector(
            t3, 1, 2, FeatureExtractionStrategy.WeightedSum, weights);
        Assert.Equal(10 * 2.0 + 11 * 1.0 + 12 * 0.5 + 13 * 1.0, wsV[0], 12);

        // Rank-2 extraction
        var t2 = new Tensor<double>(new[] { 3, 4 });
        for (int s = 0; s < 3; s++)
            for (int f = 0; f < 4; f++)
                t2[s, f] = s * 4 + f;
        var v2 = FeatureSelectorHelper<double, Tensor<double>>.ExtractFeatureVector(
            t2, 2, 2, FeatureExtractionStrategy.Mean, new Dictionary<int, double>());
        Assert.Equal(2, v2.Length);
        Assert.Equal(2.0, v2[0], 12);
        Assert.Equal(6.0, v2[1], 12);

        // Rank-4 tensor subset
        var t4 = new Tensor<double>(new[] { 2, 3, 2, 2 });
        for (int i = 0; i < t4.Length; i++) t4.AsWritableSpan()[i] = i;
        var t4Sub = FeatureSelectorHelper<double, Tensor<double>>.CreateFeatureSubset(t4, new List<int> { 2, 0 });
        Assert.Equal(new[] { 2, 2, 2, 2 }, t4Sub.Shape.ToArray());
        Assert.Equal(t4[0, 2, 1, 0], t4Sub[0, 0, 1, 0], 12);
        Assert.Equal(t4[1, 0, 0, 1], t4Sub[1, 1, 0, 1], 12);
    }

    // -------------------------------------------------------------------------
    // 5. SchedulerTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void SchedulerTensorOps_DoubleAndFloat_Parity()
    {
        var table = new Vector<double>(new[] { 0.99, 0.95, 0.80, 0.50, 0.20 });
        var idx = new[] { 4, 2, 0 };
        var gathered = SchedulerTensorOps.Gather(table, idx);
        Assert.Equal(new[] { 0.20, 0.80, 0.99 }, gathered.ToArray());

        var sigmas = SchedulerTensorOps.KarrasSigmas(table, idx);
        Assert.Equal(4, sigmas.Length);
        Assert.Equal(Math.Sqrt(0.80 / 0.20), sigmas[0], 12);
        Assert.Equal(Math.Sqrt(0.20 / 0.80), sigmas[1], 12);
        Assert.Equal(Math.Sqrt(0.01 / 0.99), sigmas[2], 12);
        Assert.Equal(0.0, sigmas[3], 12);

        var modelOut = new Vector<double>(new[] { 1.0, -2.0, 3.0 });
        var sample = new Vector<double>(new[] { 4.0, 5.0, -6.0 });
        double sigma = 2.5;
        var x0 = SchedulerTensorOps.SigmaSpaceVPredictionToSample(modelOut, sample, sigma);
        double denom = sigma * sigma + 1.0;
        for (int i = 0; i < 3; i++)
            Assert.Equal(sample[i] / denom - modelOut[i] * sigma / Math.Sqrt(denom), x0[i], 12);

        var nodes = new Vector<double>(new[] { 0.0, 1.0, 2.5 });
        var lag = SchedulerTensorOps.LagrangeBasis(nodes, 1.0);
        Assert.Equal(0.0, lag[0], 12);
        Assert.Equal(1.0, lag[1], 12);
        Assert.Equal(0.0, lag[2], 12);

        var integ = SchedulerTensorOps.IntegrateLagrangeBasis(nodes, 0.0, 2.5);
        // Partition of unity: integral of sum L_j = 2.5
        Assert.Equal(2.5, integ[0] + integ[1] + integ[2], 10);
        // Exact integrals of each basis polynomial over [0, 2.5], in node order.
        Assert.Equal(5.0 / 24.0, integ[0], 12);
        Assert.Equal(125.0 / 72.0, integ[1], 12);
        Assert.Equal(5.0 / 9.0, integ[2], 12);

        var offsets = new Vector<double>(new[] { 0.0, -0.5, -1.2, -2.0 });
        var adams = SchedulerTensorOps.ExponentialAdamsCoefficients(offsets, 0.3, 1.5);
        Assert.Equal(4, adams.Length);
        // Sum of weights = c * J_0 = 1 - exp(-c * h)
        Assert.Equal(1.0 - Math.Exp(-0.45), adams[0] + adams[1] + adams[2] + adams[3], 10);
        // Independent reference: b_i = c * integral over [-h, 0] of e^{c u} l_i(u) du by composite Simpson.
        {
            double hA = 0.3, cA = 1.5;
            const int intervals = 2000;
            double step = hA / intervals;
            for (int j = 0; j < 4; j++)
            {
                double acc = 0.0;
                for (int q = 0; q <= intervals; q++)
                {
                    double u = -hA + q * step;
                    double basis = 1.0;
                    for (int k = 0; k < 4; k++)
                    {
                        if (k != j) basis *= (u - offsets[k]) / (offsets[j] - offsets[k]);
                    }
                    double wq = (q == 0 || q == intervals) ? 1.0 : (q % 2 == 1 ? 4.0 : 2.0);
                    acc += wq * Math.Exp(cA * u) * basis;
                }
                Assert.Equal(cA * acc * step / 3.0, adams[j], 9);
            }
        }

        var rhs = new Vector<double>(new[] { 1.0, 2.0, 3.0 });
        var w = SchedulerTensorOps.SolveTransposedVandermonde(nodes, rhs);
        for (int k = 0; k < 3; k++)
        {
            double lhs = 0.0;
            for (int i = 0; i < 3; i++) lhs += w[i] * Math.Pow(nodes[i], k);
            Assert.Equal(rhs[k], lhs, 10);
        }

        var terms = new List<Vector<double>>
        {
            new Vector<double>(new[] { 1.0, 2.0, 3.0 }),
            new Vector<double>(new[] { -1.0, 0.5, 2.0 }),
        };
        var coeffs = new Vector<double>(new[] { 0.25, -2.0 });
        var weighted = SchedulerTensorOps.AddWeightedSum(sample, coeffs, terms);
        for (int i = 0; i < 3; i++)
            Assert.Equal(sample[i] + 0.25 * terms[0][i] - 2.0 * terms[1][i], weighted[i], 12);

        // Float parity
        var x0F = SchedulerTensorOps.SigmaSpaceVPredictionToSample(
            new Vector<float>(new[] { 1f, -2f }),
            new Vector<float>(new[] { 4f, 5f }),
            0.5f);
        Assert.Equal(4f / 1.25f - 1f * 0.5f / (float)Math.Sqrt(1.25), x0F[0], 5);
    }

    // -------------------------------------------------------------------------
    // 6. ResamplingTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void ResamplingTensorOps_DoubleAndFloat_Parity()
    {
        var y = new Vector<double>(new[] { 2.0, 0.0, double.NaN, 2.0, -0.0, 1.0, 2.0 });
        var counts = ResamplingTensorOps.ClassCounts(y);
        Assert.Equal(3, counts.Count);
        Assert.Equal(2.0, counts.Keys[0]);
        Assert.Equal(3, counts[2.0]);
        Assert.Equal(0.0, counts.Keys[1]);
        Assert.Equal(2, counts[0.0]);
        Assert.Equal(1.0, counts.Keys[2]);
        Assert.Equal(1, counts[1.0]);

        var indices = ResamplingTensorOps.ClassIndices(y, 2.0);
        Assert.Equal(new[] { 0, 3, 6 }, indices);

        var data = new Tensor<double>(new[] { 5, 2 });
        data[0, 0] = 0.0; data[0, 1] = 0.0;
        data[1, 0] = 3.0; data[1, 1] = 4.0; // dist 5
        data[2, 0] = 1.0; data[2, 1] = 0.0; // dist 1
        data[3, 0] = 0.0; data[3, 1] = 1.0; // dist 1 (tie -> comes after 2)
        data[4, 0] = double.NaN; data[4, 1] = 0.0; // NaN

        var dists = ResamplingTensorOps.Distances(data, 0, new[] { 1, 2, 3, 4 });
        Assert.Equal(5.0, dists[0], 12);
        Assert.Equal(1.0, dists[1], 12);
        Assert.Equal(1.0, dists[2], 12);
        Assert.True(double.IsNaN(dists[3]));

        // Nearest: NaN comes first, ties keep candidate order
        var nearest = ResamplingTensorOps.Nearest(data, 0, new[] { 0, 1, 3, 2, 4 }, 3);
        Assert.Equal(new[] { 4, 3, 2 }, nearest);

        // NearestOther: NaN excluded, lowest index wins tie
        Assert.Equal(2, ResamplingTensorOps.NearestOther(data, 0));

        var interp = ResamplingTensorOps.Interpolate(
            new Vector<double>(new[] { 1.0, 2.0, 3.0 }),
            new Vector<double>(new[] { 5.0, 6.0, 7.0 }),
            0.25);
        Assert.Equal(new[] { 2.0, 3.0, 4.0 }, interp.ToArray());

        Assert.Equal(new[] { 0, 2, 4 }, ResamplingTensorOps.RowsExcept(5, new List<int> { 1, 3, 99 }));

        var mx = new Matrix<double>(2, 2);
        mx[0, 0] = 1; mx[0, 1] = 2; mx[1, 0] = 3; mx[1, 1] = 4;
        var my = new Vector<double>(new[] { 0.0, 1.0 });
        var (ax, ay) = ResamplingTensorOps.Append(mx, my,
            new List<Vector<double>> { new Vector<double>(new[] { 5.0, 6.0 }) },
            new List<double> { 1.0 });
        Assert.Equal(3, ax.Rows);
        Assert.Equal(2, ax.Columns);
        double[,] expectedAx = { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 } };
        for (int r = 0; r < 3; r++)
            for (int cIdx = 0; cIdx < 2; cIdx++)
                Assert.Equal(expectedAx[r, cIdx], ax[r, cIdx], 12);
        Assert.Equal(new[] { 0.0, 1.0, 1.0 }, ay.ToArray());

        // Float parity
        var yF = new Vector<float>(new[] { 1f, 0f, float.NaN, 1f });
        var cF = ResamplingTensorOps.ClassCounts(yF);
        Assert.Equal(2, cF.Count);
        Assert.Equal(2, cF[1f]);
    }

    // -------------------------------------------------------------------------
    // 7. Benchmark harness (median of 7 runs after 2 warmups)
    // -------------------------------------------------------------------------

    [Fact]
    public void Wave8_Hotpath_Benchmarks()
    {
        var rng = new Random(42);

        // 1. WeightFunctionHelper
        var resArr = new double[50_000];
        for (int i = 0; i < resArr.Length; i++) resArr[i] = rng.NextDouble() * 10.0 - 5.0;
        var resVec = new Vector<double>(resArr);

        var bHuber = Measure(() => WeightFunctionHelper<double>.CalculateWeights(resVec, WeightFunction.Huber, 1.345));
        var bBisq = Measure(() => WeightFunctionHelper<double>.CalculateWeights(resVec, WeightFunction.Bisquare, 4.685));
        var bAnd = Measure(() => WeightFunctionHelper<double>.CalculateWeights(resVec, WeightFunction.Andrews, 1.339));

        // 2. RegressionHelper
        var regX = new Matrix<double>(2000, 64);
        var regY = new Vector<double>(2000);
        for (int i = 0; i < regX.Rows; i++)
        {
            regY[i] = rng.NextDouble() * 10.0;
            for (int j = 0; j < regX.Columns; j++) regX[i, j] = rng.NextDouble() * 100.0;
        }
        var bCenterScale = Measure(() => RegressionHelper<double>.CenterAndScale(regX, regY));

        // 3. TimeSeriesHelper
        var tsArr = new double[20_000];
        for (int i = 0; i < tsArr.Length; i++) tsArr[i] = rng.NextDouble() * 2.0 - 1.0;
        var tsVec = new Vector<double>(tsArr);
        var arCoeffs = new Vector<double>(12);
        for (int i = 0; i < 12; i++) arCoeffs[i] = 0.05;

        var bDiff = Measure(() => TimeSeriesHelper<double>.DifferenceSeries(resVec, 2));
        var bArRes = Measure(() => TimeSeriesHelper<double>.CalculateARResiduals(tsVec, arCoeffs));
        var bAcf = Measure(() => TimeSeriesHelper<double>.CalculateMultipleAutoCorrelation(tsVec, 24));

        // 4. FeatureSelectorHelper
        var fsM = new Matrix<double>(2000, 128);
        var fsIdx = new List<int>(64);
        for (int j = 0; j < 64; j++) fsIdx.Add(j * 2);
        var bFsMat = Measure(() => FeatureSelectorHelper<double, Matrix<double>>.CreateFeatureSubset(fsM, fsIdx));

        var fsT4 = new Tensor<double>(new[] { 64, 32, 16, 16 });
        var fsT4Idx = new List<int>(16);
        for (int j = 0; j < 16; j++) fsT4Idx.Add(j * 2);
        var bFsT4 = Measure(() => FeatureSelectorHelper<double, Tensor<double>>.CreateFilteredData(fsT4, fsT4Idx));

        var fsT3 = new Tensor<double>(new[] { 256, 32, 16 });
        var emptyDict = new Dictionary<int, double>();
        var bFsExt = Measure(() =>
        {
            for (int f = 0; f < 32; f++)
                FeatureSelectorHelper<double, Tensor<double>>.ExtractFeatureVector(fsT3, f, 256, FeatureExtractionStrategy.Mean, emptyDict);
        });

        // 5. SchedulerTensorOps
        var alphas = new double[1000];
        for (int i = 0; i < 1000; i++) alphas[i] = 0.999 - i * 0.0009;
        var alphasVec = new Vector<double>(alphas);
        var timesteps = new int[50];
        for (int i = 0; i < 50; i++) timesteps[i] = i * 20;
        var bKarras = Measure(() =>
        {
            for (int k = 0; k < 200; k++) SchedulerTensorOps.KarrasSigmas(alphasVec, timesteps);
        });

        var sampleVec = new Vector<double>(resArr);
        var bVPred = Measure(() => SchedulerTensorOps.SigmaSpaceVPredictionToSample(resVec, sampleVec, 2.5));

        var terms = new List<Vector<double>> { resVec, sampleVec, resVec, sampleVec };
        var wCoeffs = new Vector<double>(new[] { 0.4, -0.2, 0.1, 0.05 });
        var bAddWeighted = Measure(() => SchedulerTensorOps.AddWeightedSum(sampleVec, wCoeffs, terms));

        var offsets = new Vector<double>(new[] { 0.0, -0.5, -1.2, -2.0 });
        var bAdams = Measure(() =>
        {
            for (int k = 0; k < 200; k++) SchedulerTensorOps.ExponentialAdamsCoefficients(offsets, 0.3, 1.5);
        });

        var nodes4 = new Vector<double>(new[] { 0.0, 0.4, 0.9, 1.5 });
        var bIntLag = Measure(() =>
        {
            for (int k = 0; k < 200; k++) SchedulerTensorOps.IntegrateLagrangeBasis(nodes4, 0.0, 1.5);
        });

        // 6. ResamplingTensorOps
        var clsArr = new double[50_000];
        for (int i = 0; i < clsArr.Length; i++) clsArr[i] = i % 10;
        var clsVec = new Vector<double>(clsArr);
        var bClsCounts = Measure(() => ResamplingTensorOps.ClassCounts(clsVec));

        var rData = new Tensor<double>(new[] { 2000, 16 });
        var rSpan = rData.AsWritableSpan();
        for (int i = 0; i < rSpan.Length; i++) rSpan[i] = rng.NextDouble();
        var bNearestOther = Measure(() =>
        {
            for (int s = 0; s < 20; s++) ResamplingTensorOps.NearestOther(rData, s);
        });

        var candAll = new int[2000];
        for (int i = 0; i < 2000; i++) candAll[i] = i;
        var bNearest = Measure(() =>
        {
            for (int s = 0; s < 10; s++) ResamplingTensorOps.Nearest(rData, s, candAll, 5);
        });

        var appX = new Matrix<double>(2000, 32);
        var appY = new Vector<double>(2000);
        var synX = new List<Vector<double>>(500);
        var synY = new List<double>(500);
        for (int i = 0; i < 500; i++)
        {
            synX.Add(new Vector<double>(32));
            synY.Add(1.0);
        }
        var bAppend = Measure(() => ResamplingTensorOps.Append(appX, appY, synX, synY));

        var removed = new List<int>(5000);
        for (int i = 0; i < 5000; i++) removed.Add(i * 10);
        var bRowsExcept = Measure(() => ResamplingTensorOps.RowsExcept(50_000, removed));

        var bInterp = Measure(() => ResamplingTensorOps.Interpolate(resVec, sampleVec, 0.35));

        void Log(string name, (double MedianMs, long AllocBytes) r)
            => _output.WriteLine($"BENCH|{name}|{r.MedianMs:F4}|{r.AllocBytes}");

        Log("WeightFunction.Huber(50k)", bHuber);
        Log("WeightFunction.Bisquare(50k)", bBisq);
        Log("WeightFunction.Andrews(50k)", bAnd);
        Log("Regression.CenterAndScale(2000x64)", bCenterScale);
        Log("TimeSeries.DifferenceSeries(50k,d=2)", bDiff);
        Log("TimeSeries.CalculateARResiduals(20k,p=12)", bArRes);
        Log("TimeSeries.CalculateMultipleACF(20k,lag=24)", bAcf);
        Log("FeatureSelector.CreateSubset.Mat(2000x128->64)", bFsMat);
        Log("FeatureSelector.CreateFiltered.T4(64x32x16x16->16)", bFsT4);
        Log("FeatureSelector.ExtractMean.T3(256x32x16,x32)", bFsExt);
        Log("Scheduler.KarrasSigmas(1000,50,x200)", bKarras);
        Log("Scheduler.SigmaSpaceVPred(50k)", bVPred);
        Log("Scheduler.AddWeightedSum(50k,4)", bAddWeighted);
        Log("Scheduler.ExpAdamsCoeffs(4,x200)", bAdams);
        Log("Scheduler.IntegrateLagrange(4,x200)", bIntLag);
        Log("Resampling.ClassCounts(50k,10cls)", bClsCounts);
        Log("Resampling.NearestOther(2000x16,x20)", bNearestOther);
        Log("Resampling.Nearest(2000x16,k=5,x10)", bNearest);
        Log("Resampling.Append(2000x32+500)", bAppend);
        Log("Resampling.RowsExcept(50k,5kList)", bRowsExcept);
        Log("Resampling.Interpolate(50k)", bInterp);
    }
}
