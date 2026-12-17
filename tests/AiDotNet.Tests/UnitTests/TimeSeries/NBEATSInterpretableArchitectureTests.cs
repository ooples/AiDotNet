using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// N-BEATS-I (Oreshkin et al. 2020, Sec. 3.3), issue #3010: the interpretable model is a trend stack (polynomial
/// basis) followed by a seasonality stack (Fourier basis), blocks share their weights within a stack when
/// <see cref="NBEATSModelOptions{T}.ShareWeightsInStack"/> is set, and the Adam options reach the optimizer.
/// </summary>
public class NBEATSInterpretableArchitectureTests
{
    // neuralforecast 3.x neuralforecast.models.nbeats.SeasonalityBasis (the same templates as the ElementAI N-BEATS
    // repository's SeasonalityBasis), its float32 templates promoted to float64; produced by executing the installed
    // class source (scratch script nbeats_basis.py). Rows are time steps, columns [cos f_0..f_K-1 | sin f_0..f_K-1].
    // harmonics 1, backcast 8, forecast 6: frequencies 0, 1, 2.
    private static readonly double[,] ForecastH1 =
    {
        { 1.0, 1.0, 1.0, 0.0, 0.0, 0.0 },
        { 1.0, 0.5000000000000001, -0.4999999999999998, 0.0, 0.8660254037844386, 0.8660254037844387 },
        { 1.0, -0.4999999999999998, -0.5000000000000004, 0.0, 0.8660254037844387, -0.8660254037844385 },
        { 1.0, -1.0, 1.0, 0.0, 1.2246467991473532e-16, -2.4492935982947064e-16 },
        { 1.0, -0.5000000000000004, -0.4999999999999992, 0.0, -0.8660254037844385, 0.8660254037844392 },
        { 1.0, 0.5000000000000001, -0.49999999999999983, 0.0, -0.8660254037844386, -0.8660254037844387 },
    };

    private static readonly double[,] BackcastH1 =
    {
        { 1.0, 1.0, 1.0, -0.0, -0.0, -0.0 },
        { 1.0, 0.5000000000000001, -0.4999999999999998, -0.0, -0.8660254037844386, -0.8660254037844387 },
        { 1.0, -0.4999999999999998, -0.5000000000000004, -0.0, -0.8660254037844387, 0.8660254037844385 },
        { 1.0, -1.0, 1.0, -0.0, -1.2246467991473532e-16, 2.4492935982947064e-16 },
        { 1.0, -0.5000000000000004, -0.4999999999999992, -0.0, 0.8660254037844385, -0.8660254037844392 },
        { 1.0, 0.5000000000000001, -0.49999999999999983, -0.0, 0.8660254037844386, 0.8660254037844387 },
        { 1.0, 1.0, 1.0, -0.0, 2.4492935982947064e-16, 4.898587196589413e-16 },
        { 1.0, 0.4999999999999997, -0.5000000000000006, -0.0, -0.8660254037844388, -0.8660254037844384 },
    };

    // harmonics 2, backcast 7, forecast 5: frequencies 0, 1, 1.5, 2.
    private static readonly double[,] ForecastH2 =
    {
        { 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0 },
        { 1.0, 0.30901699437494745, -0.30901699437494734, -0.8090169943749473, 0.0, 0.9510565162951535, 0.9510565162951536, 0.5877852522924732 },
        { 1.0, -0.8090169943749473, -0.8090169943749475, 0.30901699437494723, 0.0, 0.5877852522924732, -0.587785252292473, -0.9510565162951536 },
        { 1.0, -0.8090169943749475, 0.8090169943749473, 0.30901699437494773, 0.0, -0.587785252292473, -0.5877852522924734, 0.9510565162951535 },
        { 1.0, 0.30901699437494723, 0.30901699437494773, -0.8090169943749477, 0.0, -0.9510565162951536, 0.9510565162951535, -0.5877852522924728 },
    };

    private static readonly double[,] BackcastH2 =
    {
        { 1.0, 1.0, 1.0, 1.0, -0.0, -0.0, -0.0, -0.0 },
        { 1.0, 0.30901699437494745, -0.30901699437494734, -0.8090169943749473, -0.0, -0.9510565162951535, -0.9510565162951536, -0.5877852522924732 },
        { 1.0, -0.8090169943749473, -0.8090169943749475, 0.30901699437494723, -0.0, -0.5877852522924732, 0.587785252292473, 0.9510565162951536 },
        { 1.0, -0.8090169943749475, 0.8090169943749473, 0.30901699437494773, -0.0, 0.587785252292473, 0.5877852522924734, -0.9510565162951535 },
        { 1.0, 0.30901699437494723, 0.30901699437494773, -0.8090169943749477, -0.0, 0.9510565162951536, -0.9510565162951535, 0.5877852522924728 },
        { 1.0, 1.0, -1.0, 1.0, -0.0, 2.4492935982947064e-16, -3.6739403974420594e-16, 4.898587196589413e-16 },
        { 1.0, 0.30901699437494773, 0.309016994374947, -0.8090169943749471, -0.0, -0.9510565162951535, 0.9510565162951538, -0.5877852522924736 },
    };

    private const double Tol = 1e-12;

    private static NBEATSModel<double> Interpretable(int lookback, int horizon, int harmonics = 1, bool share = false,
        int blocksPerStack = 1) => new(new NBEATSModelOptions<double>
    {
        LookbackWindow = lookback,
        ForecastHorizon = horizon,
        NumStacks = 2,
        NumBlocksPerStack = blocksPerStack,
        HiddenLayerSize = 8,
        NumHiddenLayers = 2,
        PolynomialDegree = 2,
        Harmonics = harmonics,
        ShareWeightsInStack = share,
        UseInterpretableBasis = true,
        Seed = 3,
    });

    private static void AssertBasis(double[,] expected, Tensor<double> actual)
    {
        Assert.Equal(new[] { expected.GetLength(0), expected.GetLength(1) }, actual.Shape.ToArray());
        var m = actual.ToMatrix();
        for (int i = 0; i < expected.GetLength(0); i++)
            for (int j = 0; j < expected.GetLength(1); j++)
                Assert.True(Math.Abs(m[i, j] - expected[i, j]) <= Tol, $"[{i},{j}] = {m[i, j]:R}, reference {expected[i, j]:R}");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void SeasonalityStack_UsesTheReferenceFourierBasis(int harmonics)
    {
        var model = harmonics == 1 ? Interpretable(8, 6, 1) : Interpretable(7, 5, 2);
        var seasonality = model.BlockSequence.Single(b => b.BasisKind == NBEATSBasisKind.Seasonality);
        AssertBasis(harmonics == 1 ? ForecastH1 : ForecastH2, seasonality.ForecastBasis);
        AssertBasis(harmonics == 1 ? BackcastH1 : BackcastH2, seasonality.BackcastBasis);
    }

    [Fact]
    public void InterpretableModel_IsATrendStackThenASeasonalityStack()
    {
        var model = Interpretable(8, 6, blocksPerStack: 3);
        Assert.Equal(
            new[] { NBEATSBasisKind.Trend, NBEATSBasisKind.Trend, NBEATSBasisKind.Trend,
                    NBEATSBasisKind.Seasonality, NBEATSBasisKind.Seasonality, NBEATSBasisKind.Seasonality },
            model.BlockSequence.Select(b => b.BasisKind).ToArray());

        // The trend basis is (i / length)^p, p = 0..2 (reference TrendBasis).
        var trend = model.BlockSequence[0].ForecastBasis.ToMatrix();
        for (int i = 0; i < 6; i++)
            for (int p = 0; p < 3; p++)
                Assert.True(Math.Abs(trend[i, p] - Math.Pow(i / 6.0, p)) <= Tol);
    }

    [Fact]
    public void InterpretableForecast_IsNotConfinedToAQuadratic()
    {
        // Before the fix every interpretable block had the degree-2 polynomial basis, so any forecast was exactly a
        // parabola over the horizon (third differences ~1e-15). With the seasonality stack the
        // untrained network's forecast has a non-polynomial part.
        var model = Interpretable(8, 6);
        var input = new Tensor<double>(new[] { 1, 8 }, new Vector<double>(new[] { 0.3, -1.2, 0.8, 2.0, -0.5, 0.1, 1.4, -0.9 }));
        double[] f = model.RunForwardStack(input).ToVector().ToArray();
        // A sequence is a quadratic in i exactly when its third differences vanish.
        double residual = Enumerable.Range(0, 3)
            .Max(i => Math.Abs(f[i + 3] - 3 * f[i + 2] + 3 * f[i + 1] - f[i]));
        Assert.True(residual > 1e-6, $"forecast is a quadratic (residual {residual:G3})");
    }

    [Fact]
    public void ShareWeightsInStack_StoresOneBlockPerStack()
    {
        var separate = Interpretable(8, 6, share: false, blocksPerStack: 3);
        var shared = Interpretable(8, 6, share: true, blocksPerStack: 3);

        // Shared: each stack's three positions are the same block, so the parameters are one block per stack.
        var sequence = shared.BlockSequence;
        Assert.Same(sequence[0], sequence[1]);
        Assert.Same(sequence[0], sequence[2]);
        Assert.Same(sequence[3], sequence[5]);
        Assert.NotSame(sequence[0], sequence[3]);
        Assert.Equal(6, separate.BlockSequence.Distinct().Count());

        long trendBlock = separate.BlockSequence[0].ParameterCount;
        long seasonalityBlock = separate.BlockSequence[3].ParameterCount;
        Assert.Equal(3 * (trendBlock + seasonalityBlock), separate.ParameterCount);
        Assert.Equal(trendBlock + seasonalityBlock, shared.ParameterCount);
    }

    [Fact]
    public void AdamOptions_ReachTheOptimizer()
    {
        var model = new NBEATSModel<double>(new NBEATSModelOptions<double>
        {
            LookbackWindow = 4, ForecastHorizon = 2, NumStacks = 2, LearningRate = 0.01,
            OptimizerBeta1 = 0.5, OptimizerBeta2 = 0.75, OptimizerEpsilon = 1e-3,
        });
        var adam = model.CreateAdamOptions();
        Assert.Equal(0.01, adam.InitialLearningRate);
        Assert.Equal(0.5, adam.Beta1);
        Assert.Equal(0.75, adam.Beta2);
        Assert.Equal(1e-3, adam.Epsilon);
    }

    [Fact]
    public void InterpretableModel_NeedsATrendAndASeasonalityStack()
    {
        Assert.Throws<ArgumentException>(() => new NBEATSModel<double>(new NBEATSModelOptions<double>
        {
            LookbackWindow = 4, ForecastHorizon = 2, NumStacks = 1, UseInterpretableBasis = true,
        }));
    }

    private static NBEATSModelOptions<double> CheckpointOptions(int harmonics) => new()
    {
        LookbackWindow = 8, ForecastHorizon = 4, NumStacks = 2, NumBlocksPerStack = 1, HiddenLayerSize = 8,
        Epochs = 2, UseInterpretableBasis = true, Harmonics = harmonics,
    };

    private static (Matrix<double> X, Vector<double> Y) CheckpointSeries()
    {
        const int n = 80;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++) { x[t, 0] = t; y[t] = Math.Sin(2 * Math.PI * t / 8.0) + 0.01 * t; }
        return (x, y);
    }

    [Fact]
    public void InterpretableCheckpoint_WithTheSameLayout_RoundTrips()
    {
        var (x, y) = CheckpointSeries();
        var saved = new NBEATSModel<double>(CheckpointOptions(harmonics: 1));
        saved.Train(x, y);
        var window = new Vector<double>(Enumerable.Range(70, 8).Select(t => y[t]).ToArray());
        var expected = saved.Predict(window, 4).ToArray();

        var restored = new NBEATSModel<double>(CheckpointOptions(harmonics: 1));
        restored.Deserialize(saved.Serialize());
        Assert.Equal(expected, restored.Predict(window, 4).ToArray());
    }

    [Fact]
    public void InterpretableCheckpoint_WithAnotherSeasonalityWidth_IsRejectedWithARetrainMessage()
    {
        // The seasonality theta width depends on the basis (harmonics 1 and 2 give 2 and 3 frequencies at H = 4),
        // as it changed between versions: a checkpoint whose seasonality slots have another width than this model's
        // cannot be restored, and must be refused instead of leaving those stacks at their initialization.
        Assert.NotEqual(
            AiDotNet.TimeSeries.NBEATSBlock<double>.SeasonalityThetaSize(1, 4),
            AiDotNet.TimeSeries.NBEATSBlock<double>.SeasonalityThetaSize(2, 4));
        var (x, y) = CheckpointSeries();
        var saved = new NBEATSModel<double>(CheckpointOptions(harmonics: 1));
        saved.Train(x, y);

        var ex = Assert.ThrowsAny<Exception>(() => new NBEATSModel<double>(CheckpointOptions(harmonics: 2)).Deserialize(saved.Serialize()));
        var messages = new System.Text.StringBuilder();
        for (Exception? e = ex; e is not null; e = e.InnerException) messages.Append(e.Message).Append(' ');
        Assert.Contains("retrain", messages.ToString(), StringComparison.OrdinalIgnoreCase);
    }
}
