using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Verifies that restarting a momentum optimizer starts from a genuinely fresh state.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class MomentumOptimizerResetTests
{
    /// <summary>
    /// Reset must clear the vector velocity used by the public update API.
    /// </summary>
    [Fact]
    public void Reset_ClearsClassicalVelocity()
    {
        var optimizer = CreateOptimizer();
        var parameter = new Vector<double>(new[] { 1.0 });
        var gradient = new Vector<double>(new[] { 1.0 });

        Assert.Equal(0.9, optimizer.StepJoined(parameter, gradient)[0], 12);
        Assert.Equal(0.81, optimizer.StepJoined(parameter, gradient)[0], 12);

        optimizer.Reset();

        Assert.Equal(0.9, optimizer.StepJoined(parameter, gradient)[0], 12);
    }

    /// <summary>
    /// Reset must clear the velocity that training loops add to the flat gradient of models that aren't networks.
    /// </summary>
    [Fact]
    public void Reset_ClearsFlatGradientVelocity()
    {
        var used = new FlatMomentumProbe();
        var gradient = new Vector<double>(new[] { 1.0, -2.0 });

        Assert.Equal(new[] { 1.0, -2.0 }, used.Momentum(gradient).ToArray());
        Assert.Equal(new[] { 1.9, -3.8 }, used.Momentum(gradient).ToArray());

        used.Reset();

        var next = new Vector<double>(new[] { 0.5, 0.25 });
        Assert.Equal(new FlatMomentumProbe().Momentum(next).ToArray(), used.Momentum(next).ToArray());
    }

    private sealed class FlatMomentumProbe : GradientDescentOptimizer<double, Matrix<double>, Vector<double>>
    {
        public FlatMomentumProbe()
            : base(null, new GradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialMomentum = 0.9 })
        {
        }

        public Vector<double> Momentum(Vector<double> gradient) => ApplyMomentum(gradient);
    }

    /// <summary>
    /// Reset must clear tape-side velocity for the same parameter object, not merely reset shared counters.
    /// </summary>
    [Fact]
    public void Reset_ClearsTapeVelocityForReusedParameters()
    {
        var optimizer = CreateOptimizer();
        var parameter = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        var gradient = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        var context = CreateContext(parameter, gradient);

        optimizer.Step(context);
        optimizer.Step(context);
        Assert.Equal(0.71, parameter[0], 12);

        parameter[0] = 1.0;
        optimizer.Reset();
        optimizer.Step(context);

        Assert.Equal(0.9, parameter[0], 12);
    }

    /// <summary>
    /// Reset must drop the velocity of device-resident steps too, so the first step after a restart cannot inherit
    /// momentum from the previous run, even when the caller reuses the same parameter tensor.
    /// </summary>
    [SkippableFact(Timeout = 60000)]
    [Trait("Category", "GPU")]
    public async Task Reset_ClearsVelocityOfDeviceResidentSteps()
    {
        await Task.Yield();
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "GPU engine unavailable.");
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var optimizer = new MomentumOptimizer<float, Tensor<float>, Tensor<float>>(
                null,
                new MomentumOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = 0.1,
                    InitialMomentum = 0.9,
                    UseAdaptiveLearningRate = false,
                });
            Tensor<float> One() => gpu.TensorMultiplyScalar(new Tensor<float>(new[] { 1.0f }, new[] { 1 }), 1f);
            var parameter = One();
            void Step() => optimizer.Step(new TapeStepContext<float>(
                new[] { parameter }, new Dictionary<Tensor<float>, Tensor<float>> { [parameter] = One() }, 0f));

            Step();
            Step();
            Assert.InRange(parameter.ToArray()[0], 0.7099f, 0.7101f);

            gpu.TensorCopy(One(), parameter);
            optimizer.Reset();
            Step();
            Assert.InRange(parameter.ToArray()[0], 0.8999f, 0.9001f);
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    private static MomentumOptimizer<double, Tensor<double>, Tensor<double>> CreateOptimizer()
    {
        return new MomentumOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.1,
                InitialMomentum = 0.9,
                UseAdaptiveLearningRate = false,
            });
    }

    private static TapeStepContext<double> CreateContext(
        Tensor<double> parameter,
        Tensor<double> gradient)
    {
        Tensor<double> Forward(Tensor<double> _, Tensor<double> __) => parameter;
        Tensor<double> Loss(Tensor<double> prediction, Tensor<double> _) => prediction;

        return new TapeStepContext<double>(
            new[] { parameter },
            new Dictionary<Tensor<double>, Tensor<double>>(TensorReferenceComparer<Tensor<double>>.Instance)
            {
                [parameter] = gradient,
            },
            1.0,
            parameter,
            parameter,
            Forward,
            Loss);
    }
}
