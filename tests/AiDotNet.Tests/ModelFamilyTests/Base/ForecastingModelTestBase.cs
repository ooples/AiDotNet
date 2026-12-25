using AiDotNet.Interfaces;
using AiDotNet.Tensors;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for financial forecasting models. Inherits financial model invariants
/// and adds forecasting-specific: temporal ordering preserved, horizon consistency,
/// and trend sensitivity.
/// </summary>
public abstract class ForecastingModelTestBase<T> : FinancialModelTestBase<T>
{
    [ScaledFact(60000)]
    public async Task ForecastHorizon_ShouldProduceOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var output = network.Predict(input);
        Assert.True(output.Length > 0, "Forecasting model produced empty forecast.");
    }

    [ScaledFact(60000)]
    public async Task DifferentHistories_DifferentForecasts()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var network = CreateNetwork();
        var history1 = CreateConstantTensor(EffectiveInputShape, 0.1);
        var history2 = CreateConstantTensor(EffectiveInputShape, 0.9);

        var forecast1 = network.Predict(history1);
        var forecast2 = network.Predict(history2);

        bool anyDifferent = false;
        int minLen = Math.Min(forecast1.Length, forecast2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(ConvertToDouble(forecast1[i]) - ConvertToDouble(forecast2[i])) > 1e-12)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent,
            "Forecasting model produces identical forecasts for different histories — ignoring input.");
    }

    /// <summary>
    /// A compiled training step must train on the batch it is given. A forward that copies numbers out of its input
    /// (the mean and scale of a window, a table of earlier values) leaves the first batch's numbers in the compiled step,
    /// and the loss of every later batch is then computed with them.
    /// </summary>
    [ScaledFact(120000)]
    public async Task CompiledTraining_OnChangingBatches_HasTheLossOfUncompiledTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var start = CreateNetwork();
        if (TrainingInvariantsNotApplicable(start)) return;

        const int steps = 3;
        var inputs = new Tensor<T>[steps];
        var targets = new Tensor<T>[steps];
        for (int i = 0; i < steps; i++)
        {
            inputs[i] = CreateRandomTensor(EffectiveInputShape, rng);
            targets[i] = CreateLossCompatibleTarget(start, ShapeCheckedOutputShape, rng);
        }

        start.Predict(inputs[0]);
        var uncompiled = Losses(compile: false);
        var repeated = Losses(compile: false);
        var compiled = Losses(compile: true);
        double tolerance = typeof(T) == typeof(double) ? 1e-4 : 1e-3;
        for (int i = 0; i < steps; i++)
        {
            double scale = Math.Max(1e-6, Math.Abs(uncompiled[i]));
            Assert.True(Math.Abs(uncompiled[i] - repeated[i]) <= tolerance * scale,
                $"Step {i + 1}: the loss is {uncompiled[i]:G6} and {repeated[i]:G6} in two uncompiled runs from the same weights. "
                + "Without a repeatable run there is nothing to compare the compiled one with.");
            Assert.True(Math.Abs(uncompiled[i] - compiled[i]) <= tolerance * scale,
                $"Step {i + 1}: the loss is {uncompiled[i]:G6} uncompiled and {compiled[i]:G6} compiled. "
                + "The compiled step keeps something of the first batch.");
        }

        double[] Losses(bool compile)
        {
            using var network = (INeuralNetworkModel<T>)start.Clone();
            using var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Push(
                new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableCompilation = compile });
            var losses = new double[steps];
            for (int i = 0; i < steps; i++)
            {
                TrainOn(network, inputs[i], targets[i]);
                losses[i] = ConvertToDouble(network.GetLastLoss());
            }

            return losses;
        }
    }
}

/// <summary>Non-generic &lt;double&gt; alias — the default for forecasting models that are not floated.</summary>
public abstract class ForecastingModelTestBase : ForecastingModelTestBase<double> { }
