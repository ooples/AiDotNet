using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Hand-computed answers for TiDE (Das et al. 2023) in its one-hidden-layer form:
/// pred = (W2 · ReLU(W1 x + b1) + b2 + Wr · x + br) · targetStd + targetMean, where x is the lookback window
/// normalised per position by the training windows' mean and population standard deviation.
/// </summary>
/// <remarks>
/// Components (b1 [H], b2, br, inputMeans [L], inputStds [L], targetMean, targetStd, W1 [H, L] row-major, W2 [H],
/// Wr [L]) are read and written at the offsets the model's ParameterLayout gives for their fields.
/// The layout test checks it against the constructor's initial values and the hand-computed training statistics.
/// Tolerance 1e-10: every value is a handful of double operations on numbers of order 1, so the only difference
/// between the model and the hand computation is the order of rounding (~1e-15).
/// </remarks>
public class TiDEModelExactAnswerTests
{
    private const int L = 3;
    private const int H = 2;
    private const double Tolerance = 1e-10;

    // Training windows (rows) and their targets. Epochs = 0, so training only fits the normalisation statistics.
    private static readonly double[][] Windows =
    {
        new[] { 1.0, 2.0, 4.0 },
        new[] { 2.0, 3.0, 1.0 },
        new[] { 3.0, 5.0, 2.0 },
        new[] { 6.0, 2.0, 5.0 },
    };

    private static readonly double[] Targets = { 2.0, 4.0, 1.0, 5.0 };

    private static readonly double[,] W1 = { { 0.5, -0.25, 0.75 }, { -1.0, 0.5, -0.5 } };
    private static readonly double[] B1 = { 0.1, -0.2 };
    private static readonly double[] W2 = { 0.8, -1.3 };
    private const double B2 = 0.05;
    private static readonly double[] Wr = { 0.2, -0.1, 0.3 };
    private const double Br = -0.15;

    private static TiDEModel<double> TrainStatisticsOnly()
    {
        var model = new TiDEModel<double>(new TiDEOptions<double>
        {
            LookbackWindow = L,
            HiddenSize = H,
            Epochs = 0,
        });
        var x = new Matrix<double>(Windows.Length, L);
        var y = new Vector<double>(Targets.Length);
        for (int i = 0; i < Windows.Length; i++)
        {
            for (int j = 0; j < L; j++) x[i, j] = Windows[i][j];
            y[i] = Targets[i];
        }

        model.Train(x, y);
        return model;
    }

    // Offsets of each component in the parameter vector, read from the model's own layout.
    private static readonly TiDEModel<double> LayoutModel = new(new TiDEOptions<double> { LookbackWindow = L, HiddenSize = H });
    private static readonly int OffB1 = Offset("_b1"), OffB2 = Offset("_b2"), OffBr = Offset("_br"),
        OffMeans = Offset("_inputMeans"), OffStds = Offset("_inputStds"), OffTargetMean = Offset("_targetMean"),
        OffTargetStd = Offset("_targetStd"), OffW1 = Offset("_w1"), OffW2 = Offset("_w2"), OffWr = Offset("_wr");
    private const int Count = 2 * H + H * L + 3 * L + 4;

    private static int Offset(string field) => checked((int)LayoutModel.ParameterLayout.Slots
        .First(s => s.StableId.EndsWith("::" + field, StringComparison.Ordinal)).Offset!.Value);

    // The fitted vector (which carries the training statistics) with the hand-chosen weights written in.
    private static Vector<double> HandParameters(TiDEModel<double> model)
    {
        var p = model.GetParameters().Clone();
        for (int h = 0; h < H; h++)
        {
            for (int l = 0; l < L; l++) p[OffW1 + h * L + l] = W1[h, l];
            p[OffB1 + h] = B1[h];
            p[OffW2 + h] = W2[h];
        }

        for (int l = 0; l < L; l++) p[OffWr + l] = Wr[l];
        p[OffB2] = B2;
        p[OffBr] = Br;
        return p;
    }

    [Fact]
    public void ParameterLayout_HoldsTheInitialWeightsAndFittedStatistics()
    {
        // The constructor sets b1 = 0, b2 = 0, Wr = 1/L (a moving average) and br = 0; Epochs = 0 keeps them and
        // fits only the statistics: window means (3, 3, 3), population stds (sqrt 3.5, sqrt 1.5, sqrt 2.5), and
        // the targets' mean 3 and std sqrt 2.5.
        var p = TrainStatisticsOnly().GetParameters();

        Assert.Equal(Count, p.Length);
        for (int h = 0; h < H; h++) Assert.Equal(0.0, p[OffB1 + h]);
        Assert.Equal(0.0, p[OffB2]);
        Assert.Equal(0.0, p[OffBr]);
        for (int l = 0; l < L; l++) Assert.Equal(1.0 / L, p[OffWr + l], 15);
        double[] stds = { Math.Sqrt(3.5), Math.Sqrt(1.5), Math.Sqrt(2.5) };
        for (int l = 0; l < L; l++)
        {
            Assert.Equal(3.0, p[OffMeans + l], 12);
            Assert.Equal(stds[l], p[OffStds + l], 12);
        }

        Assert.Equal(3.0, p[OffTargetMean], 12);
        Assert.Equal(Math.Sqrt(2.5), p[OffTargetStd], 12);
    }

    [Fact]
    public void PredictSingle_OneActiveAndOneInactiveHiddenUnit_MatchesHandComputation()
    {
        var model = TrainStatisticsOnly();
        model.SetParameters(HandParameters(model));

        double[] query = { 4.0, 1.0, 3.0 };

        // Per-position mean and population standard deviation of the training windows.
        var normalized = new double[L];
        for (int l = 0; l < L; l++)
        {
            double mean = 0.0;
            foreach (var row in Windows) mean += row[l];
            mean /= Windows.Length;
            double variance = 0.0;
            foreach (var row in Windows) variance += (row[l] - mean) * (row[l] - mean);
            double std = Math.Sqrt(variance / Windows.Length);
            normalized[l] = (query[l] - mean) / std;
        }

        // By hand: means (3, 3, 3), stds (sqrt 3.5, sqrt 1.5, sqrt 2.5), so x = (1/sqrt 3.5, -2/sqrt 1.5, 0).
        Assert.Equal(1.0 / Math.Sqrt(3.5), normalized[0], 14);
        Assert.Equal(-2.0 / Math.Sqrt(1.5), normalized[1], 14);
        Assert.Equal(0.0, normalized[2], 14);

        double output = B2 + Br;
        for (int h = 0; h < H; h++)
        {
            double z = B1[h];
            for (int l = 0; l < L; l++) z += W1[h, l] * normalized[l];

            // Unit 0: 0.5/sqrt3.5 + 0.5/sqrt1.5 + 0.1 > 0 (active); unit 1: -1/sqrt3.5 - 1/sqrt1.5 - 0.2 < 0.
            if (h == 0) Assert.True(z > 0.5, $"hidden unit 0 should be active, z = {z}");
            if (h == 1) Assert.True(z < -0.5, $"hidden unit 1 should be inactive, z = {z}");
            output += W2[h] * Math.Max(0.0, z);
        }

        for (int l = 0; l < L; l++) output += Wr[l] * normalized[l];

        // Targets (2, 4, 1, 5): mean 3, population variance 2.5.
        double expected = output * Math.Sqrt(2.5) + 3.0;

        double actual = model.PredictSingle(new Vector<double>(query));

        Assert.Equal(expected, actual, Tolerance);
    }

    [Fact]
    public void PredictSingle_InactiveUnitWeightsDoNotMatter_ActiveUnitDecoderWeightDoes()
    {
        // Changing W2 of the inactive unit leaves the prediction unchanged; changing W2 of the active unit moves it
        // by delta * ReLU(z0) * targetStd exactly.
        double[] query = { 4.0, 1.0, 3.0 };
        double x0 = 1.0 / Math.Sqrt(3.5), x1 = -2.0 / Math.Sqrt(1.5);
        double z0 = W1[0, 0] * x0 + W1[0, 1] * x1 + B1[0];

        var model = TrainStatisticsOnly();
        var p = HandParameters(model);
        model.SetParameters(p);
        double baseline = model.PredictSingle(new Vector<double>(query));

        var inactiveChanged = p.Clone();
        inactiveChanged[OffW2 + 1] = 7.0;
        model.SetParameters(inactiveChanged);
        Assert.Equal(baseline, model.PredictSingle(new Vector<double>(query)), Tolerance);

        var activeChanged = p.Clone();
        activeChanged[OffW2] = W2[0] + 0.5;
        model.SetParameters(activeChanged);
        Assert.Equal(baseline + 0.5 * z0 * Math.Sqrt(2.5), model.PredictSingle(new Vector<double>(query)), Tolerance);
    }
}
