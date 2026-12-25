using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Fixtures;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Engines;

/// <summary>
/// <c>CalculateLossAndGradientGpu</c> for <c>float</c> must give the CPU's loss and its gradient, including the scale:
/// a gradient without the division by the element count trains with a learning rate that many times too large.
/// </summary>
[Collection(EngineCurrentGlobalStateCollection.Name)]
public class FloatLossOnGpuEngineTests
{
    private static readonly Dictionary<string, Func<LossFunctionBase<float>>> Losses = new()
    {
        ["BinaryCrossEntropy"] = () => new BinaryCrossEntropyLoss<float>(),
        ["CategoricalCrossEntropy"] = () => new CategoricalCrossEntropyLoss<float>(),
        // Large enough that a constant offset by epsilon shows.
        ["Charbonnier"] = () => new CharbonnierLoss<float>(epsilon: 0.1),
        ["CrossEntropy"] = () => new CrossEntropyLoss<float>(),
        ["ElasticNet"] = () => new ElasticNetLoss<float>(),
        ["Exponential"] = () => new ExponentialLoss<float>(),
        ["Focal"] = () => new FocalLoss<float>(),
        ["Hinge"] = () => new HingeLoss<float>(),
        ["Huber"] = () => new HuberLoss<float>(),
        // Smooth L1 equals Huber only for a delta of one.
        ["Huber, delta 0.3"] = () => new HuberLoss<float>(delta: 0.3),
        ["LogCosh"] = () => new LogCoshLoss<float>(),
        ["MeanAbsoluteError"] = () => new MeanAbsoluteErrorLoss<float>(),
        ["MeanSquaredError"] = () => new MeanSquaredErrorLoss<float>(),
        ["ModifiedHuber"] = () => new ModifiedHuberLoss<float>(),
        ["Poisson"] = () => new PoissonLoss<float>(),
        ["Quantile, 0.8"] = () => new QuantileLoss<float>(quantile: 0.8),
        ["SquaredHinge"] = () => new SquaredHingeLoss<float>(),
    };

    // These take a logarithm of the prediction, so only probabilities are valid inputs.
    private static readonly string[] ProbabilitiesOnly =
        { "BinaryCrossEntropy", "CategoricalCrossEntropy", "CrossEntropy", "Focal", "Poisson" };

    public static TheoryData<string, bool> Cases
    {
        get
        {
            var cases = new TheoryData<string, bool>();
            foreach (var name in Losses.Keys)
            {
                cases.Add(name, false);
                if (!ProbabilitiesOnly.Contains(name)) cases.Add(name, true);
            }

            return cases;
        }
    }

    private static T On<T>(IEngine engine, Func<T> action)
    {
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = engine;
            return action();
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void FloatLossAndGradient_MatchTheCpu(string name, bool signed)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU.");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No GPU backend.");
        if (backend is null) return;

        var shape = new[] { 3, 4 };
        // Probabilities with one-hot classes, or signed scores with -1/+1 labels that reach every branch of the margin losses.
        float[] predictions = signed
            ? new[] { 0.4f, -1.7f, 2.3f, -0.6f, 1.4f, 0.2f, -2.5f, 0.9f, -0.3f, 1.8f, -1.2f, 0.7f }
            : new[] { 0.13f, 0.27f, 0.41f, 0.19f, 0.31f, 0.11f, 0.23f, 0.35f, 0.17f, 0.37f, 0.07f, 0.39f };
        float[] targets = signed
            ? new[] { 1f, 1f, 1f, -1f, -1f, -1f, -1f, 1f, 1f, -1f, 1f, 1f }
            : new[] { 0f, 0f, 1f, 0f, 1f, 0f, 0f, 0f, 0f, 0f, 0f, 1f };
        Tensor<float> Make(float[] values) => new((float[])values.Clone(), shape);

        var (expectedLoss, expected) = On(new CpuEngine(), () =>
        {
            var result = Losses[name]().ComputeLossAndGradient(Make(predictions), Make(targets));
            return (result.Loss, result.Gradient.ToArray());
        });
        var (actualLoss, actual) = On(gpu, () =>
        {
            var result = Losses[name]().CalculateLossAndGradientGpu(
                GpuTensorHelper.UploadToGpu<float>(backend, Make(predictions), GpuTensorRole.Input),
                GpuTensorHelper.UploadToGpu<float>(backend, Make(targets), GpuTensorRole.Input));
            return (result.Loss, result.Gradient.ToArray());
        });

        Assert.Equal(expected.Length, actual.Length);
        bool same = Close(expectedLoss, actualLoss) && expected.Zip(actual, Close).All(close => close);
        Assert.True(same,
            $"{name}: loss CPU {expectedLoss:R}, GPU {actualLoss:R}{Environment.NewLine}" +
            $"gradient CPU {string.Join(" ", expected)}{Environment.NewLine}gradient GPU {string.Join(" ", actual)}");
    }

    [SkippableTheory]
    [InlineData("Hinge")]
    [InlineData("Huber")]
    [InlineData("LogCosh")]
    [InlineData("MeanAbsoluteError")]
    [InlineData("MeanSquaredError")]
    [InlineData("Poisson")]
    [InlineData("SquaredHinge")]
    public void FloatScalarOutput_PairsTargetsByRow(string name)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU.");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No GPU backend.");
        if (backend is null) return;

        var shape = new[] { 2, 1 };
        Tensor<float> Predictions(int[] dimensions) => new(new[] { 0.2f, 0.8f }, dimensions);
        Tensor<float> Targets(int[] dimensions) => new(new[] { 1f, name == "Poisson" ? 0f : -1f }, dimensions);
        var expected = On(new CpuEngine(), () => Losses[name]().ComputeLossAndGradient(Predictions(shape), Targets(shape)));
        if (name == "Hinge") Assert.True(Close(1.3f, expected.Loss));
        foreach (var output in new[] { new[] { 2 }, shape })
        foreach (var dimensions in new[] { new[] { 2 }, shape })
        {
            var actual = On(gpu, () => Losses[name]().CalculateLossAndGradientGpu(
                GpuTensorHelper.UploadToGpu<float>(backend, Predictions(output), GpuTensorRole.Input),
                GpuTensorHelper.UploadToGpu<float>(backend, Targets(dimensions), GpuTensorRole.Input)));
            Assert.Equal(output, actual.Gradient.Shape.ToArray());
            Assert.True(Close(expected.Loss, actual.Loss));
            Assert.True(expected.Gradient.ToArray().Zip(actual.Gradient.ToArray(), Close).All(equal => equal));
        }
    }

    private static bool Close(float expected, float actual) =>
        Math.Abs((double)expected - actual) <= 1e-5 * Math.Max(1.0, Math.Abs((double)expected));
}
