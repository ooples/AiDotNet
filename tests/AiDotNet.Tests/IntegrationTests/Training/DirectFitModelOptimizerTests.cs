using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Interfaces;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A gradient optimizer configured for a model that fits completely in its own <c>Train</c> used to replace that
/// fit: it never called <c>Train</c>, stepped its own initial parameters, and reported no error (#2759: ridge
/// regression R² -1097 under Adam against 0.979 from its closed form). The builder now trains such a model with its
/// own method and warns.
/// </summary>
public class DirectFitModelOptimizerTests
{
    [Fact]
    public void Classical_model_bases_declare_that_they_fit_in_train()
    {
        Assert.True(((IDirectFitModel)new RidgeRegression<double>()).FitsInTrain);
        Assert.True(((IDirectFitModel)new DecisionTreeRegression<double>()).FitsInTrain);
        Assert.True(((IDirectFitModel)new GradientBoostingRegression<double>()).FitsInTrain);
        Assert.True(((IDirectFitModel)new SupportVectorRegression<double>()).FitsInTrain);
    }

    [Fact(Timeout = 120000)]
    public async Task Ridge_with_adam_configured_keeps_its_closed_form_fit_on_unscaled_data()
    {
        var (x, y) = UnscaledData(samples: 160, seed: 42);
        var (xTest, yTest) = UnscaledData(samples: 60, seed: 4242);
        var model = new RidgeRegression<double>();
        using var warnings = new WarningCollector();

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Matrix<double>, Vector<double>>(model))
            .BuildAsync();

        double r2 = RSquared(result.Predict(xTest), yTest);
        Assert.True(r2 > 0.9, $"Ridge under a configured Adam optimizer scored R² {r2} on held-out data; its closed-form fit scores above 0.9.");
        Assert.Contains(warnings.Messages, m => m.Contains("AdamOptimizer was configured for RidgeRegression"));
    }

    [Fact(Timeout = 120000)]
    public async Task Decision_tree_with_adam_configured_is_trained_by_tree_induction()
    {
        var (x, y) = UnscaledData(samples: 160, seed: 7);
        var (xTest, yTest) = UnscaledData(samples: 60, seed: 77);
        var model = new DecisionTreeRegression<double>();
        using var warnings = new WarningCollector();

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Matrix<double>, Vector<double>>(model))
            .BuildAsync();

        double r2 = RSquared(result.Predict(xTest), yTest);
        Assert.True(r2 > 0.8, $"A decision tree under a configured Adam optimizer scored R² {r2} on held-out data.");
        Assert.Contains(warnings.Messages, m => m.Contains("AdamOptimizer was configured for DecisionTreeRegression"));
    }

    /// <summary>
    /// The builder's regularization is applied in a gradient step. With no optimizer configured it used to promote
    /// the default to Adam, which replaced the closed-form fit in the same way.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Ridge_with_builder_regularization_keeps_its_closed_form_fit()
    {
        var (x, y) = UnscaledData(samples: 160, seed: 11);
        var (xTest, yTest) = UnscaledData(samples: 60, seed: 1111);
        using var warnings = new WarningCollector();

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureRegularization(new L2Regularization<double, Matrix<double>, Vector<double>>())
            .BuildAsync();

        double r2 = RSquared(result.Predict(xTest), yTest);
        Assert.True(r2 > 0.9, $"Ridge with builder-level regularization scored R² {r2} on held-out data.");
        Assert.Contains(warnings.Messages, m => m.Contains("ConfigureRegularization has no effect on RidgeRegression"));
    }

    /// <summary>A non-gradient optimizer calls the model's Train, so it is kept and nothing is reported.</summary>
    [Fact(Timeout = 120000)]
    public async Task Ridge_with_a_non_gradient_optimizer_configured_is_not_warned_about()
    {
        var (x, y) = UnscaledData(samples: 160, seed: 13);
        var model = new RidgeRegression<double>();
        using var warnings = new WarningCollector();

        await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(model)
            .ConfigureOptimizer(new NormalOptimizer<double, Matrix<double>, Vector<double>>(model))
            .BuildAsync();

        Assert.DoesNotContain(warnings.Messages, m => m.Contains("was configured for RidgeRegression"));
    }

    // Three features that are the same signal at very different scales (1, 50, 2000), so the default optimizer's
    // feature selection fits well from any subset, while gradient steps from an arbitrary start cannot: the raw
    // scales put the loss surface far outside what a default learning rate covers in a default iteration budget.
    private static (Matrix<double> X, Vector<double> Y) UnscaledData(int samples, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        double[] scales = { 1.0, 50.0, 2000.0 };
        var x = new Matrix<double>(samples, scales.Length);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            double signal = 10.0 + 10.0 * random.NextDouble();
            for (int j = 0; j < scales.Length; j++)
            {
                x[i, j] = signal * scales[j] * (1.0 + 0.01 * (random.NextDouble() - 0.5));
            }

            y[i] = 3.0 * signal + 5.0 + 0.1 * (random.NextDouble() - 0.5);
        }

        return (x, y);
    }

    private static double RSquared(Vector<double> predicted, Vector<double> actual)
    {
        Assert.Equal(actual.Length, predicted.Length);
        double mean = 0.0;
        for (int i = 0; i < actual.Length; i++) mean += actual[i];
        mean /= actual.Length;
        double residual = 0.0, total = 0.0;
        for (int i = 0; i < actual.Length; i++)
        {
            residual += (actual[i] - predicted[i]) * (actual[i] - predicted[i]);
            total += (actual[i] - mean) * (actual[i] - mean);
        }

        return 1.0 - residual / total;
    }

    private sealed class WarningCollector : TraceListener, IDisposable
    {
        private readonly ConcurrentQueue<string> _messages = new();

        public WarningCollector() => Trace.Listeners.Add(this);

        public string[] Messages => _messages.ToArray();

        public override void Write(string? message)
        {
            if (message is not null) _messages.Enqueue(message);
        }

        public override void WriteLine(string? message)
        {
            if (message is not null) _messages.Enqueue(message);
        }

        public new void Dispose()
        {
            Trace.Listeners.Remove(this);
            base.Dispose();
        }
    }
}
