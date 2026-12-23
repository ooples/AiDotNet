using AiDotNet.Data.Loaders;
using AiDotNet.FederatedLearning.Adapters;
using AiDotNet.FederatedLearning.Graph;
using AiDotNet.FederatedLearning.Privacy;
using AiDotNet.FederatedLearning.Privacy.Accounting;
using AiDotNet.FederatedLearning.Vertical;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing.FeatureSelection.Privacy;
using AiDotNet.Regression;
using Xunit;

namespace AiDotNet.Tests.FederatedLearning;

/// <summary>
/// Differential privacy numbers against dp-accounting (Google), Opacus (Meta) and closed forms. The reference values come
/// from tools/reference-data/differential_privacy_accounting.py.
/// </summary>
public class DifferentialPrivacyReferenceTests
{
    // ---------------------------------------------------------------- calibration

    [Theory]
    [InlineData(0.01, 1e-5, 243.785437675678)]
    [InlineData(0.1, 1e-6, 36.3046904261958)]
    [InlineData(0.5, 1e-5, 7.03182667558249)]
    [InlineData(1.0, 1e-5, 3.73063163481594)]
    [InlineData(1.0, 1e-9, 5.4952661572383)]
    [InlineData(3.0, 1e-5, 1.39059345667454)]
    [InlineData(8.0, 1e-6, 0.652935384358216)]
    [InlineData(50.0, 1e-5, 0.149760607560836)]
    public void GaussianNoiseMultiplier_IsTheSmallestValidOne(double epsilon, double delta, double expected)
    {
        double actual = DifferentialPrivacyMath.GaussianNoiseMultiplier(epsilon, delta);
        Assert.InRange(actual / expected, 1.0 - 1e-9, 1.0 + 1e-6);
    }

    [Theory]
    [InlineData(1.0, 1e-5, 3.73063163481594)]
    [InlineData(8.0, 1e-6, 0.652935384358216)]
    public void GaussianMechanism_NoiseCoversReplacingAnyInput(double epsilon, double delta, double multiplier)
    {
        // Two inputs clipped to C = 1.5 are up to 2C = 3 apart, so the noise needs a deviation of 3 times the multiplier.
        const int n = 40000;
        double expected = 3.0 * multiplier;

        var vector = new GaussianDifferentialPrivacyVector<double>(clipNorm: 1.5, randomSeed: 5)
            .ApplyPrivacy(new Vector<double>(n), epsilon, delta);
        var model = new GaussianDifferentialPrivacy<double>(clipNorm: 1.5, randomSeed: 5)
            .ApplyPrivacy(new Dictionary<string, double[]> { ["w"] = new double[n] }, epsilon, delta);

        Assert.InRange(Deviation(vector.ToArray()) / expected, 0.98, 1.02);
        Assert.InRange(Deviation(model["w"]) / expected, 0.98, 1.02);
    }

    [Fact]
    public void GaussianMechanism_RefusesValuesThatCannotBeClipped()
    {
        var dp = new GaussianDifferentialPrivacyVector<double>(clipNorm: 1.0, randomSeed: 5);
        Assert.ThrowsAny<ArgumentException>(() => dp.ApplyPrivacy(new Vector<double>(new[] { 1.0, double.NaN }), 1.0, 1e-5));
        Assert.ThrowsAny<ArgumentException>(() => dp.ApplyPrivacy(new Vector<double>(new[] { double.PositiveInfinity, 0.0 }), 1.0, 1e-5));
        Assert.Equal(0.0, dp.GetPrivacyBudgetConsumed());
    }

    // ---------------------------------------------------------------- accounting

    [Theory]
    [InlineData(1.0, 1, 1e-5, 4.728507067217623)]
    [InlineData(1.0, 10, 1e-5, 19.05359753163139)]
    [InlineData(4.0, 100, 1e-5, 14.132226163159334)]
    [InlineData(3.7303, 3, 1e-6, 2.232210332437881)]
    [InlineData(20.0, 5000, 1e-7, 25.241107312925102)]
    [InlineData(0.5, 1, 1e-5, 10.725509696418232)]
    public void RdpAccountant_MatchesDpAccounting(double noiseMultiplier, int rounds, double delta, double expected)
    {
        var accountant = new RdpPrivacyAccountant();
        for (int i = 0; i < rounds; i++) accountant.AddGaussian(noiseMultiplier);
        Assert.InRange(accountant.GetEpsilonAtDelta(delta) / expected, 1.0 - 1e-9, 1.0 + 1e-9);
    }

    [Theory]
    [InlineData(1, 1.0925943253068011)]
    [InlineData(10, 3.9146521418591878)]
    [InlineData(100, 15.425359454666548)]
    public void RdpAccountant_AddsUpRoundsOfTheGaussianMechanism(int rounds, double expected)
    {
        // Rounds with epsilon 1 and delta 1e-5 have noise multiplier 3.7306. A smaller sampling rate must not lower the total:
        // nothing here proves how the clients were drawn.
        var accountant = new RdpPrivacyAccountant();
        for (int i = 0; i < rounds; i++) accountant.AddRound(1.0, 1e-5, samplingRate: 0.1);
        Assert.InRange(accountant.GetEpsilonAtDelta(1e-5) / expected, 1.0 - 1e-6, 1.0 + 1e-6);
    }

    [Fact]
    public void BasicAccountant_RefusesADeltaItHasNoProofFor()
    {
        var accountant = new BasicCompositionPrivacyAccountant();
        accountant.AddRound(0.5, 1e-5, 1.0);
        accountant.AddRound(0.5, 1e-5, 1.0);
        Assert.Equal(1.0, accountant.GetEpsilonAtDelta(2e-5), 12);
        Assert.Throws<InvalidOperationException>(() => accountant.GetEpsilonAtDelta(1e-5));
    }

    [Theory]
    [InlineData(1, 4.728507067217623)]
    [InlineData(10, 19.05359753163139)]
    public void DpFedLora_ReportsTheTotalOfDpAccounting(int rounds, double expected)
    {
        var strategy = new DPFedLoRA<double>(
            modelDim: 100, rank: 1, noiseMultiplier: 1.0, clipNorm: 1.0,
            numAdaptedLayers: 1, layerInputDim: 1, layerOutputDim: 1, seed: 42);
        var clients = new Dictionary<int, Vector<double>> { [0] = new(new[] { 0.1, 0.2 }), [1] = new(new[] { 0.3, 0.1 }) };
        for (int i = 0; i < rounds; i++) strategy.AggregateAdapters(clients, null);

        Assert.InRange(strategy.ComputePrivacySpent(1e-5) / expected, 1.0 - 1e-9, 1.0 + 1e-9);
        Assert.Equal(1, strategy.EstimateMaxRounds(targetEpsilon: 5.0, delta: 1e-5));
    }

    [Fact]
    public void DpFedLora_WithoutNoiseHasNoEpsilon()
    {
        var strategy = new DPFedLoRA<double>(
            modelDim: 100, rank: 1, noiseMultiplier: 0.0, clipNorm: 1.0,
            numAdaptedLayers: 1, layerInputDim: 1, layerOutputDim: 1, seed: 42);
        strategy.AggregateAdapters(new Dictionary<int, Vector<double>> { [0] = new(new[] { 0.1, 0.2 }) }, null);
        Assert.Throws<InvalidOperationException>(() => strategy.ComputePrivacySpent(1e-5));
        Assert.Equal(0, strategy.EstimateMaxRounds());
    }

    // ---------------------------------------------------------------- shuffling

    [Theory]
    [InlineData(0.5, 10_000, 2e-6, 0.0938681618520289)]
    [InlineData(1.0, 100_000, 2e-6, 0.0725549248870049)]
    [InlineData(2.0, 1_000_000, 2e-8, 0.0711604053039872)]
    [InlineData(4.0, 1_000_000, 2e-6, 0.200985229523744)]
    public void Shuffling_AmplifiesByTheoremThreeOne(double localEpsilon, int clients, double delta, double expected)
    {
        // Half of delta pays for the shuffling bound, so the reference values belong to delta / 2.
        var dp = new ShuffleModelDP<double>(localEpsilon);
        Assert.InRange(dp.ComputeEffectiveEpsilon(clients, delta) / expected, 1.0 - 1e-9, 1.0 + 1e-9);

        int needed = dp.ComputeMinClientsNeeded(expected, delta);
        Assert.InRange(needed, (int)(clients * 0.999), clients + 1);
    }

    [Theory]
    [InlineData(8.0, 1000)]
    [InlineData(1.0, 100)]
    public void Shuffling_TooFewClientsClaimNoAmplification(double localEpsilon, int clients)
    {
        Assert.Equal(localEpsilon, new ShuffleModelDP<double>(localEpsilon).ComputeEffectiveEpsilon(clients, 1e-5));
    }

    // ---------------------------------------------------------------- labels and graphs

    [Fact]
    public void LabelProtection_CountsEveryReleaseAndStopsAtTheLimit()
    {
        var protector = new LabelDifferentialPrivacy<double>(epsilon: 1.0, delta: 1e-5, maxGradientNorm: 1.0, seed: 3, totalEpsilon: 2.0);
        var gradient = new Tensor<double>(new[] { 0.1, 0.2 }, new[] { 2 });

        int calls = 0;
        Assert.Throws<InvalidOperationException>(() =>
        {
            while (calls < 100)
            {
                protector.ProtectGradients(gradient);
                calls++;
            }
        });

        double spent = protector.GetPrivacyBudgetSpent().Epsilon;
        Assert.InRange(calls, 1, 99);
        Assert.InRange(spent, 1.0, 2.0);

        var losses = new LabelDifferentialPrivacy<double>(epsilon: 1.0, seed: 3);
        losses.ProtectLoss(0.5);
        Assert.True(losses.GetPrivacyBudgetSpent().Epsilon > 0.0);
    }

    [Fact]
    public void LabelProtection_BoundsTheLossBeforeTheNoise()
    {
        // Laplace noise of scale 2C / epsilon = 0.002 on a loss clamped to C = 1.
        var protector = new LabelDifferentialPrivacy<double>(epsilon: 1000.0, maxGradientNorm: 1.0, seed: 3);
        Assert.InRange(protector.ProtectLoss(50.0), 0.9, 1.1);
        Assert.ThrowsAny<ArgumentException>(() => protector.ProtectLoss(double.NaN));
    }

    [Fact]
    public void GraphEmbeddings_AreClippedPerNode()
    {
        // Node 0 is clipped from (30, 40) to (0.6, 0.8); node 1 is inside the bound and stays (0.3, 0).
        var privacy = new GraphNeighborhoodPrivacy<double>(epsilon: 1e7, delta: 1e-5, sensitivity: 1.0);
        var noisy = privacy.PrivatizeEmbeddings(new Tensor<double>(new[] { 30.0, 40.0, 0.3, 0.0 }, new[] { 4 }), embeddingDim: 2).ToArray();
        Assert.Equal(0.6, noisy[0], 1);
        Assert.Equal(0.8, noisy[1], 1);
        Assert.Equal(0.3, noisy[2], 1);
        Assert.Equal(0.0, noisy[3], 1);
    }

    // ---------------------------------------------------------------- feature selection

    [Fact]
    public void FeatureSelection_CountsFitsAndTreatsNaNAsZero()
    {
        var x = new Matrix<double>(40, 3);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++)
        {
            y[i] = i % 2 == 0 ? 1.0 : -1.0;
            x[i, 0] = y[i];
            x[i, 1] = 0.1;
            x[i, 2] = -0.1;
        }

        x[0, 0] = double.NaN;

        var withZero = x.Clone();
        withZero[0, 0] = 0.0;
        Assert.Equal(
            DifferentialPrivacySelector<double>.Utilities(withZero, y, 1.0, 1.0).ToArray(),
            DifferentialPrivacySelector<double>.Utilities(x, y, 1.0, 1.0).ToArray());

        var selector = new DifferentialPrivacySelector<double>(1, 500.0, 3, null, 1.0, 1.0);
        Assert.Equal(0.0, selector.PrivacySpent);
        selector.Fit(x, y);
        selector.Fit(x, y);
        Assert.Equal(1000.0, selector.PrivacySpent);
        Assert.Equal(new[] { 0 }, selector.SelectedIndices);
    }

    // ---------------------------------------------------------------- the federated trainer

    [Fact(Timeout = 120000)]
    public async Task Training_StopsBeforeTheTotalEpsilonIsExceeded()
    {
        var options = Options(DifferentialPrivacyMode.Central);
        options.MaxRounds = 10;
        options.PrivacyAccountant = FederatedPrivacyAccountant.Basic;
        options.PrivacyEpsilon = 0.5;
        options.MaxPrivacyEpsilon = 1.6;

        var metadata = (await BuildAsync(options)).GetFederatedLearningMetadata();

        Assert.NotNull(metadata);
        Assert.Equal(3, metadata.RoundsCompleted);
        Assert.Equal(1.5, metadata.TotalPrivacyBudgetConsumed, 12);
        Assert.Contains("MaxPrivacyEpsilon", metadata.Notes);
    }

    [Fact(Timeout = 120000)]
    public async Task Training_RefusesALimitBelowOneRound()
    {
        var options = Options(DifferentialPrivacyMode.LocalAndCentral);
        options.PrivacyAccountant = FederatedPrivacyAccountant.Basic;
        options.PrivacyEpsilon = 1.0;
        options.MaxPrivacyEpsilon = 1.5;
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => BuildAsync(options));
        Assert.Contains("MaxPrivacyEpsilon", error.Message);
    }

    [Theory]
    [InlineData(DifferentialPrivacyMode.Local, 4, 1.0)]
    [InlineData(DifferentialPrivacyMode.Central, 4, 1.0)]
    [InlineData(DifferentialPrivacyMode.LocalAndCentral, 4, 2.0)]
    public async Task Training_ReportsWhatTheRoundsSpent(DifferentialPrivacyMode mode, int clients, double perRound)
    {
        var options = Options(mode);
        options.NumberOfClients = clients;
        options.PrivacyAccountant = FederatedPrivacyAccountant.Basic;

        var metadata = (await BuildAsync(options)).GetFederatedLearningMetadata();

        Assert.NotNull(metadata);
        Assert.All(metadata.RoundMetrics, round => Assert.Equal(perRound, round.PrivacyBudgetConsumed, 12));
        Assert.Equal(perRound * metadata.RoundsCompleted, metadata.TotalPrivacyBudgetConsumed, 12);
        Assert.Equal(metadata.TotalPrivacyDeltaConsumed, metadata.ReportedDelta, 15);
    }

    [Fact(Timeout = 120000)]
    public async Task Training_RefusesSettingsWithoutAKnownBound()
    {
        var median = Options(DifferentialPrivacyMode.Central);
        median.AggregationStrategy = FederatedAggregationStrategy.Median;
        await Assert.ThrowsAsync<InvalidOperationException>(() => BuildAsync(median));

        var shuffledRdp = Options(DifferentialPrivacyMode.Shuffle);
        await Assert.ThrowsAsync<InvalidOperationException>(() => BuildAsync(shuffledRdp));

        var byCount = Options(DifferentialPrivacyMode.Central);
        byCount.ClientSelection = new ClientSelectionOptions { Strategy = FederatedClientSelectionStrategy.WeightedRandom };
        await Assert.ThrowsAsync<InvalidOperationException>(() => BuildAsync(byCount));
    }

    private static FederatedLearningOptions Options(DifferentialPrivacyMode mode) => new()
    {
        NumberOfClients = 4,
        MaxRounds = 2,
        ClientSelectionFraction = 1.0,
        LocalEpochs = 1,
        AggregationStrategy = FederatedAggregationStrategy.FedAvg,
        Seed = 123,
        MinRoundsBeforeConvergence = 1000,
        UseDifferentialPrivacy = true,
        DifferentialPrivacyMode = mode,
        DifferentialPrivacyClipNorm = 1.0,
        PrivacyAccountant = FederatedPrivacyAccountant.Rdp,
        PrivacyEpsilon = 1.0,
        PrivacyDelta = 1e-5
    };

    private static Task<AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>> BuildAsync(FederatedLearningOptions options)
    {
        var x = new Matrix<double>(20, 2);
        var y = new Vector<double>(20);
        for (int i = 0; i < 20; i++)
        {
            x[i, 0] = i;
            x[i, 1] = i * 2;
            y[i] = i;
        }

        var model = new MultipleRegression<double>();
        model.SetParameters(new Vector<double>(new[] { 1.0 }));
        return new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(model)
            .ConfigureOptimizer(new FederatedNoOpOptimizer(model))
            .ConfigureFederatedLearning(options)
            .BuildAsync();
    }

    private static double Deviation(double[] values)
    {
        double mean = values.Average();
        return Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
    }
}
