using System;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.FederatedLearning.Privacy.Accounting;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using Xunit;

namespace AiDotNet.Tests.FederatedLearning;

/// <summary>
/// Regression tests for issue #2918: the RDP accountant dropped the squared sensitivity (epsilon scaled with
/// 1/clipNorm^2), FedProx never applied its proximal term (mu = 1000 trained bit-identically to FedAvg), and the
/// federated trainer could not clone optimizers whose constructor is (model, options, IEngine? engine = null).
/// </summary>
public class FedProxAccountantAndOptimizerCloneTests
{
    [Theory]
    [InlineData(1.0)]
    [InlineData(10.0)]
    [InlineData(0.1)]
    public void RdpEpsilon_DoesNotDependOnClipNorm(double clipNorm)
    {
        var accountant = new RdpPrivacyAccountant(clipNorm: clipNorm);
        for (int r = 0; r < 10; r++) accountant.AddRound(1.0, 1e-5, 1.0);

        // Mironov 2017: RDP(alpha) = alpha / (2 z^2) per round, with z = 3.73063 for epsilon 1 and delta 1e-5.
        // Reference value from Google's dp-accounting for ten such rounds.
        Assert.Equal(3.9146521418591878, accountant.GetEpsilonAtDelta(1e-5), 1e-5);
    }

    private static (Matrix<double> X, Vector<double> Y) HeterogeneousData()
    {
        var x = new Matrix<double>(80, 2);
        var y = new Vector<double>(80);
        for (int i = 0; i < 80; i++)
        {
            double a = ((i * 37) % 23) / 11.0 - 1.0;
            double b = ((i * 53) % 29) / 14.0 - 1.0;
            x[i, 0] = a;
            x[i, 1] = b;
            y[i] = i < 40 ? 3 * a - 2 * b + 1 : -a + 4 * b - 2;
        }

        return (x, y);
    }

    private static async Task<double[]> Run(FederatedAggregationStrategy strategy, double mu, bool gradientDescent = false)
    {
        var (x, y) = HeterogeneousData();
        var model = new MultipleRegression<double>();
        model.SetParameters(new Vector<double>(3));
        IOptimizer<double, Matrix<double>, Vector<double>> optimizer = gradientDescent
            ? new GradientDescentOptimizer<double, Matrix<double>, Vector<double>>(model)
            : new AdamOptimizer<double, Matrix<double>, Vector<double>>(model,
                new AdamOptimizerOptions<double, Matrix<double>, Vector<double>> { Seed = 5 });
        var fl = new FederatedLearningOptions
        {
            NumberOfClients = 2, MaxRounds = 3, ClientSelectionFraction = 1.0, LocalEpochs = 5,
            AggregationStrategy = strategy, ProximalMu = mu, Seed = 123,
            MinRoundsBeforeConvergence = 3, ConvergenceThreshold = 0.0,
        };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureFederatedLearning(fl)
            .BuildAsync();

        var p = result.Predict(x);
        var outputs = new double[4];
        for (int i = 0; i < 4; i++) outputs[i] = p[i];
        return outputs;
    }

    [Fact(Timeout = 120000)]
    public async Task FedProx_LargeMu_DiffersFromFedAvg_AndZeroMuMatchesIt()
    {
        var fedAvg = await Run(FederatedAggregationStrategy.FedAvg, 0.01);
        var fedProxZero = await Run(FederatedAggregationStrategy.FedProx, 0.0);
        var fedProxLarge = await Run(FederatedAggregationStrategy.FedProx, 1000.0);

        Assert.Equal(fedAvg, fedProxZero);
        Assert.NotEqual(fedAvg, fedProxLarge);
        foreach (var v in fedProxLarge) Assert.False(double.IsNaN(v) || double.IsInfinity(v));
    }

    [Fact(Timeout = 120000)]
    public async Task FederatedBuild_WithGradientDescentOptimizer_Succeeds()
    {
        // GradientDescentOptimizer(model, options = null, IEngine? engine = null) could not be cloned per client.
        var predictions = await Run(FederatedAggregationStrategy.FedAvg, 0.01, gradientDescent: true);
        foreach (var v in predictions) Assert.False(double.IsNaN(v) || double.IsInfinity(v));
    }

    [Fact]
    public void RdpEpsilon_HugeClipNorm_DoesNotOverflow()
    {
        var accountant = new RdpPrivacyAccountant(clipNorm: 1e154);
        for (int r = 0; r < 10; r++) accountant.AddRound(1.0, 1e-5, 1.0);
        Assert.Equal(3.348851762, accountant.GetEpsilonAtDelta(1e-5), 1e-6);
    }

    private static Task<double[]> RunWith(IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
        MultipleRegression<double> model, double mu)
    {
        var (x, y) = HeterogeneousData();
        var fl = new FederatedLearningOptions
        {
            NumberOfClients = 2, MaxRounds = 1, ClientSelectionFraction = 1.0, LocalEpochs = 2,
            AggregationStrategy = FederatedAggregationStrategy.FedProx, ProximalMu = mu, Seed = 123,
            MinRoundsBeforeConvergence = 1, ConvergenceThreshold = 0.0,
        };

        return BuildAndPredict(x, y, model, optimizer, fl);
    }

    private static async Task<double[]> BuildAndPredict(Matrix<double> x, Vector<double> y, MultipleRegression<double> model,
        IOptimizer<double, Matrix<double>, Vector<double>> optimizer, FederatedLearningOptions fl)
    {
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureFederatedLearning(fl)
            .BuildAsync();
        var p = result.Predict(x);
        return new[] { p[0] };
    }

    [Fact(Timeout = 120000)]
    public async Task FedProx_NonFiniteMu_IsRejected()
    {
        var model = new MultipleRegression<double>();
        model.SetParameters(new Vector<double>(3));
        var optimizer = new AdamOptimizer<double, Matrix<double>, Vector<double>>(model,
            new AdamOptimizerOptions<double, Matrix<double>, Vector<double>> { Seed = 5 });
        await Assert.ThrowsAnyAsync<Exception>(() => RunWith(optimizer, model, double.NaN));
    }

    [Fact(Timeout = 120000)]
    public async Task FedProx_RelativeStepAdafactor_IsRejectedInsteadOfSkippingTheProximalTerm()
    {
        var model = new MultipleRegression<double>();
        model.SetParameters(new Vector<double>(3));
        var optimizer = new AdafactorOptimizer<double, Matrix<double>, Vector<double>>(model);
        var ex = await Assert.ThrowsAnyAsync<Exception>(() => RunWith(optimizer, model, 1.0));
        Assert.Contains("relative step", ex.ToString());
    }
}
