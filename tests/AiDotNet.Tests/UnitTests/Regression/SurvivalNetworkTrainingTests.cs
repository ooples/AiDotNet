using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// The penalties, the held-out rows and the expected time of the survival networks.
/// </summary>
/// <remarks>
/// The reference values come from the same training written with torch 2.16 (losses from the papers, penalties written into
/// the loss, torch.optim.Adam), started from the same weights. They do not come from running the authors' programs.
/// </remarks>
public class SurvivalNetworkTrainingTests
{
    private const int Rows = 24;

    private static (Matrix<double> X, Vector<double> Times, Vector<double> Events, Vector<double> Causes) Data()
    {
        var x = new Matrix<double>(Rows, 2);
        var times = new Vector<double>(Rows);
        var events = new Vector<double>(Rows);
        var causes = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = Math.Sin(1.7 * i);
            x[i, 1] = Math.Cos(2.3 * i);
            times[i] = (5 * Math.Exp(-0.7 * x[i, 0])) + (0.31 * i);
            events[i] = i % 4 == 0 ? 0 : 1;
            causes[i] = i % 4 == 0 ? 0 : 1 + (i % 2);
        }

        return (x, times, events, causes);
    }

    private static DeepSurvOptions<double> Surv(double l1 = 0, double l2 = 0.001) => new()
    {
        NumHiddenLayers = 1, HiddenLayerSize = 4, Seed = 5, Epochs = 30, BatchSize = Rows, LearningRate = 0.02, DropoutRate = 0,
        UseBatchNormalization = false, EarlyStoppingPatience = null, L1Regularization = l1, L2Regularization = l2,
    };

    private static DeepHitOptions<double> Hit(double l2 = 0.001, double outputL1 = 0, double? outputL2 = null) => new()
    {
        NumSharedLayers = 1, NumCauseLayers = 1, HiddenLayerSize = 4, NumTimeBins = 4, NumRisks = 2, Seed = 5, Epochs = 30,
        BatchSize = Rows, LearningRate = 0.02, DropoutRate = 0, EarlyStoppingPatience = null, L2Regularization = l2,
        OutputL1Regularization = outputL1, OutputL2Regularization = outputL2,
    };

    private static async Task<double[]> Risks(DeepSurvOptions<double> options)
    {
        var (x, times, events, _) = Data();
        var model = new DeepSurv<double>(options);
        await model.TrainAsync(x, times, events);
        double[] risks = model.PredictRiskScores(x).ToArray();

        // The Cox loss doesn't depend on the output bias, whose gradient is only rounding: compare the differences to row 0.
        return risks.Skip(1).Select(risk => risk - risks[0]).ToArray();
    }

    private static async Task<double[]> Masses(DeepHitOptions<double> options)
    {
        var (x, times, _, causes) = Data();
        var model = new DeepHit<double>(options);
        await model.TrainAsync(x, times, causes);
        return model.PredictPMF(x).ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    [Theory(Timeout = 60000)]
    [Trait("category", "unit")]
    [InlineData(0, 0.001, new[] { 0.963594323896, -0.188424838636, -0.832442319697, 0.644837227376 })]
    [InlineData(0.02, 0, new[] { 0.838733181542, -0.090475915942, -0.661312070365, 0.603268948766 })]
    [InlineData(0.02, 0.05, new[] { 0.799859614154, -0.034347001695, -0.571935201611, 0.606085311429 })]
    public async Task DeepSurv_PenaltiesMatchTorch(double l1, double l2, double[] expected)
        => AssertClose(expected, await Risks(Surv(l1, l2)));

    [Theory(Timeout = 60000)]
    [Trait("category", "unit")]
    [InlineData(0.001, 0, double.NaN, new[] { 0.002811923654, 0.011557557258, 0.044972165363, 0.318195542489, 0.041673038534, 0.309931160681, 0.161507140513, 0.053889966185 })]
    [InlineData(0.02, 0, 0, new[] { 0.008029524221, 0.019538884278, 0.055506522024, 0.25742228458, 0.062675271674, 0.270640636521, 0.205065429664, 0.056637904886 })]
    [InlineData(0.001, 0.01, 0.03, new[] { 0.008623361879, 0.045203221032, 0.080215592591, 0.25986292258, 0.060044807006, 0.258890984579, 0.176114015271, 0.053283045358 })]
    public async Task DeepHit_PenaltiesMatchTorch(double l2, double outputL1, double outputL2, double[] expected)
        => AssertClose(expected, await Masses(Hit(l2, outputL1, double.IsNaN(outputL2) ? null : outputL2)));

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task DeepHit_OutputL2IsL2WhenNotSet()
    {
        double[] unset = await Masses(Hit(0.02));
        Assert.Equal(unset, await Masses(Hit(0.02, 0, 0.02)));
        Assert.NotEqual(unset, await Masses(Hit(0.02, 0, 0.0)));
    }

    [Theory(Timeout = 60000)]
    [Trait("category", "unit")]
    [InlineData(-0.1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public async Task UnusablePenalties_AreRefused(double value)
    {
        await Task.Yield();
        void Refused(string setting, Action create) =>
            Assert.Contains(setting, Assert.Throws<ArgumentOutOfRangeException>(create).Message);
        Refused("L1Regularization", () => new DeepSurv<double>(new DeepSurvOptions<double> { L1Regularization = value }));
        Refused("L2Regularization", () => new DeepSurv<double>(new DeepSurvOptions<double> { L2Regularization = value }));
        Refused("L2Regularization", () => new DeepHit<double>(new DeepHitOptions<double> { L2Regularization = value }));
        Refused("OutputL1Regularization", () => new DeepHit<double>(new DeepHitOptions<double> { OutputL1Regularization = value }));
        Refused("OutputL2Regularization", () => new DeepHit<double>(new DeepHitOptions<double> { OutputL2Regularization = value }));
        Refused("ValidationFraction", () => new DeepSurv<double>(new DeepSurvOptions<double> { ValidationFraction = value }));
        Refused("ValidationFraction", () => new DeepHit<double>(new DeepHitOptions<double> { ValidationFraction = value }));
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task HoldOut_KeepsTheShareOfEvents()
    {
        await Task.Yield();
        var events = new Vector<double>(Enumerable.Range(0, 100).Select(i => i < 30 ? 1.0 : 0.0).ToArray());
        var (training, heldOut) = SurvivalNetworkOps.HoldOut(events, 0.2, new Random(1));
        Assert.Equal(20, heldOut.Length);
        Assert.Equal(6, heldOut.Count(row => events[row] == 1));
        Assert.Equal(Enumerable.Range(0, 100), training.Concat(heldOut).OrderBy(row => row));
        Assert.Equal(heldOut, SurvivalNetworkOps.HoldOut(events, 0.2, new Random(1)).HeldOut);
        Assert.Empty(SurvivalNetworkOps.HoldOut(events, 0, new Random(1)).HeldOut);
        Assert.Throws<ArgumentException>(() => SurvivalNetworkOps.HoldOut(events, 0.01, new Random(1)));
        Assert.Throws<ArgumentException>(() => SurvivalNetworkOps.HoldOut(events, 0.99, new Random(1)));
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task HeldOutRows_ChangeTheFitAndStayReproducible()
    {
        DeepSurvOptions<double> surv = Surv();
        surv.ValidationFraction = 0.25;
        DeepHitOptions<double> hit = Hit();
        hit.ValidationFraction = 0.25;
        double[] risks = await Risks(surv), masses = await Masses(hit);
        Assert.Equal(risks, await Risks(surv));
        Assert.Equal(masses, await Masses(hit));
        Assert.NotEqual(risks, await Risks(Surv()));
        Assert.NotEqual(masses, await Masses(Hit()));
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task ExpectedTime_CountsThoseWithoutAnEvent()
    {
        // Group 1 nearly always has a late event; group 0 rarely has one, but then early. The time given an event would
        // call group 0 the one at risk.
        var random = new Random(7);
        const int rows = 200;
        var x = new Matrix<double>(rows, 1);
        var times = new Vector<double>(rows);
        var events = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i % 2;
            events[i] = random.NextDouble() < (i % 2 == 1 ? 0.9 : 0.1) ? 1 : 0;
            times[i] = events[i] == 0 ? 10 : (5 * (i % 2)) + 0.1 + (4.8 * random.NextDouble());
        }

        var model = new DeepHit<double>(new DeepHitOptions<double> { NumTimeBins = 10, HiddenLayerSize = 8, Seed = 5 });
        await model.TrainAsync(x, times, events);
        double[] expected = model.PredictExpectedTime(x).ToArray();
        Assert.Equal(expected, model.Predict(x).ToArray());
        Assert.True(expected[0] > expected[1], $"without event {expected[0]}, with event {expected[1]}");
        Assert.InRange(expected[0], 9.0, 10.0);
        Assert.InRange(expected[1], 6.5, 9.0);
    }
}
