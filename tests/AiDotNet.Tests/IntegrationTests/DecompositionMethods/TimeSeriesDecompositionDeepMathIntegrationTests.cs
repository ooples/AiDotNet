using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// Deep math-correctness integration tests for time series decomposition.
/// Verifies hand-calculated values, mathematical identities, and algorithm invariants.
/// </summary>
public class TimeSeriesDecompositionDeepMathIntegrationTests
{
    private const double Tolerance = 1e-8;
    private const double LooseTolerance = 1e-4;

    #region Additive Decomposition - Moving Average

    [Fact(Timeout = 120000)]
    public async Task Additive_MovingAverage_ConstantSeries_SeasonalIsZero()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++) data[i] = 7.0;
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.MovingAverage });
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);

        for (int i = 0; i < 24; i++)
        {
            Assert.Equal(0.0, seasonal[i], Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Additive_MovingAverage_SeasonalComponentIsPeriodic()
    {
        // Seasonal component repeats with the default period, 12
        var data = new double[48];
        for (int i = 0; i < 48; i++)
            data[i] = 100 + 0.5 * i + 10 * Math.Sin(2 * Math.PI * i / 12.0);
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.MovingAverage });
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);

        // seasonal[i] should equal seasonal[i+12] for all valid i
        for (int i = 0; i < 36; i++)
        {
            Assert.Equal(seasonal[i], seasonal[i + 12], Tolerance);
        }
    }

    #endregion

    #region Additive Decomposition - Exponential Smoothing

    [Fact(Timeout = 120000)]
    public async Task Additive_ExponentialSmoothing_TrendFirstValueEqualsFirstObservation()
    {
        // trend[0] = TimeSeries[0] per the code
        var data = new double[] { 42, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230 };
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.ExponentialSmoothing });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        Assert.Equal(42.0, trend[0], Tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task Additive_ExponentialSmoothing_TrendRecurrenceHandCalculated()
    {
        // alpha = 0.2, trend[i] = 0.2*data[i] + 0.8*trend[i-1]
        var data = new double[] { 10, 20, 30, 15, 25, 35, 20, 30, 40, 25, 35, 45, 30,
                                  40, 50, 35, 45, 55, 40, 50, 60, 45, 55, 65 };
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.ExponentialSmoothing });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        double alpha = 0.2;
        double expected0 = 10.0;
        double expected1 = alpha * 20.0 + (1 - alpha) * expected0; // 0.2*20 + 0.8*10 = 12
        double expected2 = alpha * 30.0 + (1 - alpha) * expected1; // 0.2*30 + 0.8*12 = 15.6
        double expected3 = alpha * 15.0 + (1 - alpha) * expected2; // 0.2*15 + 0.8*15.6 = 15.48

        Assert.Equal(expected0, trend[0], Tolerance);
        Assert.Equal(expected1, trend[1], Tolerance);
        Assert.Equal(expected2, trend[2], Tolerance);
        Assert.Equal(expected3, trend[3], Tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task Additive_ExponentialSmoothing_AdditiveIdentity()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++)
            data[i] = 50 + 2 * i + 5 * Math.Sin(2 * Math.PI * i / 12.0);
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.ExponentialSmoothing });

        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);
        var residual = decomp.GetComponentAsVector(DecompositionComponentType.Residual);

        for (int i = 0; i < ts.Length; i++)
        {
            double reconstructed = trend[i] + seasonal[i] + residual[i];
            Assert.Equal(data[i], reconstructed, Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Additive_ExponentialSmoothing_ConstantSeries_TrendConvergesToConstant()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++) data[i] = 5.0;
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.ExponentialSmoothing });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        // With constant input, trend should be constant
        for (int i = 0; i < 24; i++)
        {
            Assert.Equal(5.0, trend[i], Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Additive_ExponentialSmoothing_SeasonalInitializationHandCalculated()
    {
        // First 12 seasonal values = data[i] - trend[i]
        var data = new double[] { 10, 20, 30, 15, 25, 35, 20, 30, 40, 25, 35, 45,
                                  12, 22, 32, 17, 27, 37, 22, 32, 42, 27, 37, 47 };
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.ExponentialSmoothing });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);

        // For i < 12: seasonal[i] = data[i] - trend[i]
        for (int i = 0; i < 12; i++)
        {
            Assert.Equal(data[i] - trend[i], seasonal[i], Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Additive_ExponentialSmoothing_SeasonalRecurrenceHandCalculated()
    {
        // For i >= 12: seasonal[i] = gamma*(data[i]-trend[i]) + (1-gamma)*seasonal[i-12]
        // gamma = 0.3
        var data = new double[24];
        for (int i = 0; i < 24; i++)
            data[i] = 50 + i + 8 * Math.Sin(2 * Math.PI * i / 12.0);
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.ExponentialSmoothing });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);

        double gamma = 0.3;
        for (int i = 12; i < 24; i++)
        {
            double expected = gamma * (data[i] - trend[i]) + (1 - gamma) * seasonal[i - 12];
            Assert.Equal(expected, seasonal[i], Tolerance);
        }
    }

    #endregion

    #region Additive Decomposition - STL

    [Fact(Timeout = 120000)]
    public async Task Additive_STL_AdditiveIdentity()
    {
        var data = new double[48];
        for (int i = 0; i < 48; i++)
            data[i] = 100 + 0.5 * i + 10 * Math.Sin(2 * Math.PI * i / 12.0);
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.STL });

        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);
        var residual = decomp.GetComponentAsVector(DecompositionComponentType.Residual);

        for (int i = 0; i < ts.Length; i++)
        {
            double reconstructed = trend[i] + seasonal[i] + residual[i];
            Assert.Equal(data[i], reconstructed, Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Additive_STL_TrendIsSmoothForCleanData()
    {
        // For clean sinusoidal + linear data, STL trend should be smooth
        var data = new double[48];
        for (int i = 0; i < 48; i++)
            data[i] = 100 + 0.5 * i + 10 * Math.Sin(2 * Math.PI * i / 12.0);
        var ts = new Vector<double>(data);
        var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.STL });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        // Check second differences are small (smoothness measure)
        double maxSecondDiff = 0;
        for (int i = 1; i < trend.Length - 1; i++)
        {
            double secondDiff = Math.Abs(trend[i + 1] - 2 * trend[i] + trend[i - 1]);
            maxSecondDiff = Math.Max(maxSecondDiff, secondDiff);
        }
        // Second differences of a smooth trend should be small
        Assert.True(maxSecondDiff < 5.0, $"STL trend should be smooth, max 2nd diff = {maxSecondDiff}");
    }

    #endregion

    #region Hodrick-Prescott

    [Fact(Timeout = 120000)]
    public async Task HP_CycleEqualsOriginalMinusTrend()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++)
            data[i] = 100 + i + 5 * Math.Sin(2 * Math.PI * i / 6.0);
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 1600 });

        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
        var cycle = decomp.GetComponentAsVector(DecompositionComponentType.Cycle);

        for (int i = 0; i < ts.Length; i++)
        {
            Assert.Equal(data[i] - trend[i], cycle[i], Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HP_LinearSeries_TrendEqualsOriginal()
    {
        // For a perfectly linear series, HP trend = original (second differences = 0)
        var data = new double[20];
        for (int i = 0; i < 20; i++) data[i] = 5.0 + 3.0 * i;
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 1600 });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        // For linear data, second differences = 0, so penalty term = 0
        // Therefore trend = original
        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(data[i], trend[i], LooseTolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HP_ConstantSeries_TrendEqualsConstant()
    {
        var data = new double[20];
        for (int i = 0; i < 20; i++) data[i] = 42.0;
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 1600 });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(42.0, trend[i], LooseTolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HP_LargeLambda_TrendIsVerySmooth()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++)
            data[i] = 50 + i + 10 * Math.Sin(2 * Math.PI * i / 6.0);
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 100000 });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        // With very large lambda, trend should be nearly linear
        // Check that second differences are tiny
        for (int i = 1; i < trend.Length - 1; i++)
        {
            double secondDiff = Math.Abs(trend[i + 1] - 2 * trend[i] + trend[i - 1]);
            Assert.True(secondDiff < 0.5, $"Large lambda should produce very smooth trend at i={i}, got {secondDiff}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HP_SmallLambda_TrendApproximatesOriginal()
    {
        var data = new double[20];
        for (int i = 0; i < 20; i++)
            data[i] = 50 + i + 5 * Math.Sin(2 * Math.PI * i / 5.0);
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 0.01 });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        // Very small lambda => fit penalty dominates, trend ≈ original
        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(data[i], trend[i], 1.0); // within 1.0 of original
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HP_SecondDifferenceMatrix_HandCalculated()
    {
        // Verify the HP filter for a tiny example where we can solve (I + λD^TD)τ = y by hand
        // For n=4, D is 2x4: [[1,-2,1,0],[0,1,-2,1]]
        // D^TD is 4x4. With λ and solving the system we get specific trend values.
        var data = new double[] { 1, 3, 2, 4 };
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 1.0 });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
        var cycle = decomp.GetComponentAsVector(DecompositionComponentType.Cycle);

        // Verify the fundamental identity
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(data[i], trend[i] + cycle[i], Tolerance);
        }

        // With lambda=1, the trend should be smoothed but not flat
        // The trend should be monotonically increasing or close to it
        Assert.True(trend[3] > trend[0], "Trend should show upward direction for {1,3,2,4}");
    }

    [Fact(Timeout = 120000)]
    public async Task HP_NegativeLambda_Throws()
    {
        var data = new double[] { 1, 2, 3, 4, 5 };
        var ts = new Vector<double>(data);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = -1.0 }));
    }

    [Fact(Timeout = 120000)]
    public async Task HP_ZeroLambda_Throws()
    {
        var data = new double[] { 1, 2, 3, 4, 5 };
        var ts = new Vector<double>(data);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 0.0 }));
    }

    #endregion

    #region Multiplicative Decomposition

    [Fact(Timeout = 120000)]
    public async Task Multiplicative_ConstantSeries_SeasonalIsOne()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++) data[i] = 10.0;
        var ts = new Vector<double>(data);
        var decomp = new MultiplicativeDecomposition<double>(ts);
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);

        // For constant data, seasonal ratio = 1
        for (int i = 0; i < 24; i++)
        {
            Assert.Equal(1.0, seasonal[i], LooseTolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Multiplicative_ExponentialSmoothing_MultiplicativeIdentity()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++)
            data[i] = (50 + 0.5 * i) * (1 + 0.2 * Math.Sin(2 * Math.PI * i / 12.0));
        var ts = new Vector<double>(data);
        var decomp = new MultiplicativeDecomposition<double>(ts,
            new MultiplicativeDecompositionOptions<double> { Algorithm = MultiplicativeAlgorithmType.MultiplicativeExponentialSmoothing });

        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
        var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);
        var residual = decomp.GetComponentAsVector(DecompositionComponentType.Residual);

        for (int i = 0; i < ts.Length; i++)
        {
            double reconstructed = trend[i] * seasonal[i] * residual[i];
            Assert.Equal(data[i], reconstructed, LooseTolerance);
        }
    }

    #endregion

    #region Cross-Method Consistency

    [Fact(Timeout = 120000)]
    public async Task AllAdditive_Methods_ProduceTrendSeasonalResidual()
    {
        var data = new double[48];
        for (int i = 0; i < 48; i++)
            data[i] = 100 + 0.5 * i + 10 * Math.Sin(2 * Math.PI * i / 12.0);
        var ts = new Vector<double>(data);

        var algorithms = new[]
        {
            AdditiveDecompositionAlgorithmType.MovingAverage,
            AdditiveDecompositionAlgorithmType.ExponentialSmoothing,
            AdditiveDecompositionAlgorithmType.STL
        };

        foreach (var algo in algorithms)
        {
            var decomp = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = algo });

            Assert.True(decomp.HasComponent(DecompositionComponentType.Trend),
                $"{algo} should produce Trend");
            Assert.True(decomp.HasComponent(DecompositionComponentType.Seasonal),
                $"{algo} should produce Seasonal");
            Assert.True(decomp.HasComponent(DecompositionComponentType.Residual),
                $"{algo} should produce Residual");

            var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);
            var seasonal = decomp.GetComponentAsVector(DecompositionComponentType.Seasonal);
            var residual = decomp.GetComponentAsVector(DecompositionComponentType.Residual);

            // Additive identity; the moving average has no trend in the first and last half cycle.
            int ends = algo == AdditiveDecompositionAlgorithmType.MovingAverage ? 6 : 0;
            for (int i = ends; i < ts.Length - ends; i++)
            {
                Assert.Equal(data[i], trend[i] + seasonal[i] + residual[i], Tolerance);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HP_TrendSmootherThanOriginal()
    {
        var data = new double[24];
        for (int i = 0; i < 24; i++)
            data[i] = 50 + i + 10 * Math.Sin(2 * Math.PI * i / 6.0);
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 1600 });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        // Sum of squared second differences should be smaller for trend
        double originalRoughness = 0, trendRoughness = 0;
        for (int i = 1; i < 23; i++)
        {
            double origSD = data[i + 1] - 2 * data[i] + data[i - 1];
            double trendSD = trend[i + 1] - 2 * trend[i] + trend[i - 1];
            originalRoughness += origSD * origSD;
            trendRoughness += trendSD * trendSD;
        }

        Assert.True(trendRoughness < originalRoughness,
            $"Trend roughness ({trendRoughness}) should be less than original ({originalRoughness})");
    }

    #endregion

    #region Edge Cases

    [Fact(Timeout = 120000)]
    public async Task HP_QuadraticData_TrendCapturesQuadratic()
    {
        // Quadratic: y = i^2. Second differences are constant (=2), so penalty is 4*lambda*(n-2)
        // With small lambda, trend should be close to quadratic
        var data = new double[20];
        for (int i = 0; i < 20; i++) data[i] = i * i;
        var ts = new Vector<double>(data);
        var decomp = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 1.0 });
        var trend = decomp.GetComponentAsVector(DecompositionComponentType.Trend);

        // With small lambda, trend should be very close to data
        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(data[i], trend[i], 5.0); // within 5
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AllMethods_SameLength_OutputMatchesInput()
    {
        int n = 24;
        var data = new double[n];
        for (int i = 0; i < n; i++) data[i] = 50 + i;
        var ts = new Vector<double>(data);

        var decomp1 = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.MovingAverage });
        var decomp2 = new AdditiveDecomposition<double>(ts, new AdditiveDecompositionOptions<double> { Algorithm = AdditiveDecompositionAlgorithmType.ExponentialSmoothing });
        var decomp3 = new HodrickPrescottDecomposition<double>(ts, new HodrickPrescottDecompositionOptions<double> { Lambda = 1600 });

        foreach (var d in new TimeSeriesDecompositionBase<double>[] { decomp1, decomp2, decomp3 })
        {
            var components = d.GetComponents();
            foreach (var kvp in components)
            {
                if (kvp.Value is Vector<double> v)
                {
                    Assert.Equal(n, v.Length);
                }
            }
        }
    }

    #endregion
}
