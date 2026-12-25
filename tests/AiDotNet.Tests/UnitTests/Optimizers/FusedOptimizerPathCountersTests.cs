using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.StateSpace;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Covers the always-on fused-path counters (#1930, ask 1: "surface the miss reason").
/// </summary>
/// <remarks>
/// <para>
/// <c>FusedOptimizerPathEvent</c> already carried the reason, but <c>Emit</c> drops anything below the
/// active <see cref="TrainingDiagnosticsConfig.Level"/>, which is <c>Silent</c> by default. So the reason
/// was only observable to someone who suspected a problem and turned diagnostics on BEFORE the run — which
/// is precisely not the situation the issue describes.
/// </para>
/// <para>
/// The issue's worked example: RWKVForecaster produced NaN across its parameter buffer after one training
/// step, intermittently, and the control arm used an optimizer with no fused spec — so compiled training
/// never engaged for that arm and nothing recorded it. The correlation with "stateful optimizers" was read
/// as an allocator fault. These tests pin that a run like that now leaves evidence behind by default.
/// </para>
/// </remarks>
/// <remarks>
/// In the existing <c>TrainingDiagnosticsSequential</c> collection because the counters and the level are
/// process-global: any training test running concurrently increments the same counters, and asserting exact
/// values against a shared counter is how a test becomes flaky rather than wrong.
/// </remarks>
[Collection("TrainingDiagnosticsSequential")]
public class FusedOptimizerPathCountersTests : IDisposable
{
    private readonly TrainingDiagnosticLevel _originalLevel;

    public FusedOptimizerPathCountersTests()
    {
        _originalLevel = TrainingDiagnosticsConfig.Level;
        TrainingDiagnosticsConfig.ResetFusedOptimizerCounters();
    }

    public void Dispose()
    {
        TrainingDiagnosticsConfig.Level = _originalLevel;
        TrainingDiagnosticsConfig.ResetFusedOptimizerCounters();
    }

    /// <summary>
    /// A miss is counted and its reason retained with diagnostics at their default Silent level.
    /// </summary>
    /// <remarks>
    /// This is the assertion that would have failed before: at Silent, <c>Emit</c> returns immediately and
    /// nothing anywhere recorded that the fused path had been skipped.
    /// </remarks>
    [Fact]
    public void MissIsRecordedAtTheDefaultSilentLevel()
    {
        TrainingDiagnosticsConfig.Level = TrainingDiagnosticLevel.Silent;

        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(
            hit: false, reason: "optimizer GradientDescentOptimizer not compatible with fused kernel");

        Assert.Equal(0, TrainingDiagnosticsConfig.FusedOptimizerHits);
        Assert.Equal(1, TrainingDiagnosticsConfig.FusedOptimizerMisses);
        Assert.Contains("not compatible with fused kernel",
            TrainingDiagnosticsConfig.LastFusedOptimizerMissReason);
    }

    /// <summary>
    /// Hits are counted too, so "the fused path never engaged" is distinguishable from "nothing trained".
    /// </summary>
    /// <remarks>
    /// A miss counter alone cannot tell those apart — both leave it at zero — and that ambiguity is what
    /// made the original investigation read the fused path as a non-variable.
    /// </remarks>
    [Fact]
    public void HitsAndMissesAreCountedSeparately()
    {
        TrainingDiagnosticsConfig.Level = TrainingDiagnosticLevel.Silent;

        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(hit: true, reason: null);
        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(hit: true, reason: null);
        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(hit: false, reason: "no trainable layers");

        Assert.Equal(2, TrainingDiagnosticsConfig.FusedOptimizerHits);
        Assert.Equal(1, TrainingDiagnosticsConfig.FusedOptimizerMisses);
        Assert.Equal("no trainable layers", TrainingDiagnosticsConfig.LastFusedOptimizerMissReason);
    }

    /// <summary>
    /// A hit does not erase the previous miss reason.
    /// </summary>
    /// <remarks>
    /// The failure this guards is a run that misses early — during warmup, say — then fuses for the rest.
    /// Clearing the reason on every hit would leave the miss count non-zero with nothing to explain it.
    /// </remarks>
    [Fact]
    public void AHitDoesNotClearTheLastMissReason()
    {
        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(hit: false, reason: "sticky-disabled from prior fallback");
        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(hit: true, reason: null);

        Assert.Equal("sticky-disabled from prior fallback",
            TrainingDiagnosticsConfig.LastFusedOptimizerMissReason);
    }

    /// <summary>
    /// Reset clears both counters and the reason, so one test's run cannot be read as another's.
    /// </summary>
    [Fact]
    public void ResetClearsCountersAndReason()
    {
        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(hit: true, reason: null);
        TrainingDiagnosticsConfig.RecordFusedOptimizerPath(hit: false, reason: "some reason");

        TrainingDiagnosticsConfig.ResetFusedOptimizerCounters();

        Assert.Equal(0, TrainingDiagnosticsConfig.FusedOptimizerHits);
        Assert.Equal(0, TrainingDiagnosticsConfig.FusedOptimizerMisses);
        Assert.Null(TrainingDiagnosticsConfig.LastFusedOptimizerMissReason);
    }

    /// <summary>
    /// An S4 model whose optimizer can run compiled still trains on the eager tape, counts every such step and says why.
    /// A compiled plan kept the discretization solved during its trace, and the loss was NaN from the first step.
    /// </summary>
    [Fact]
    public void AModelThatCannotCompile_TrainsEagerly_AndReportsEveryStep()
    {
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            TrainingDiagnosticsConfig.Level = TrainingDiagnosticLevel.Silent;
            using var model = new S4<float>(
                new NeuralNetworkArchitecture<float>(
                    inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 4),
                new S4Options<float>
                {
                    ContextLength = 16, ForecastHorizon = 4, ModelDimension = 8, StateDimension = 4, NumLayers = 1,
                    DropoutRate = 0, HippoMaxLearningRate = null,
                },
                new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null));
            var input = new Tensor<float>(new[] { 1, 16, 1 });
            for (int i = 0; i < input.Length; i++) input[i] = (float)Math.Sin(i);
            var target = new Tensor<float>(new[] { 1, 4 });
            for (int i = 0; i < target.Length; i++) target[i] = 0.1f * i;

            for (int step = 0; step < 3; step++)
            {
                model.Train(input, target);
                float loss = model.GetLastLoss();
                Assert.False(float.IsNaN(loss) || float.IsInfinity(loss), $"loss {loss} at step {step}");
            }

            Assert.Equal(0, TrainingDiagnosticsConfig.FusedOptimizerHits);
            Assert.Equal(3, TrainingDiagnosticsConfig.FusedOptimizerMisses);
            Assert.Contains("state space", TrainingDiagnosticsConfig.LastFusedOptimizerMissReason);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
        }
    }

    // A network with an Adam optimizer. With an unsupported op, its last layer throws while a plan is traced.
    private static FeedForwardNeuralNetwork<float> Network(bool unsupportedOp)
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(4),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        };
        if (unsupportedOp)
        {
            layers.Add(new LambdaLayer<float>(new[] { 1 }, new[] { 1 },
                x => GradientRecording.IsTrainingTrace ? throw new NotSupportedException("this op has no compiled form") : x,
                backwardFunction: null, activationFunction: (IActivationFunction<float>)new IdentityActivation<float>()));
        }

        return new FeedForwardNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: 4, outputSize: 1, layers: layers),
            optimizer: new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null),
            lossFunction: new MeanSquaredErrorLoss<float>(),
            options: new FeedForwardNeuralNetworkOptions { Seed = 17 });
    }

    private static void Train(NeuralNetworkBase<float> network, int steps)
    {
        var input = new Tensor<float>(new[] { 3, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = (float)Math.Sin(i + 1);
        var target = new Tensor<float>(new[] { 3, 1 });
        for (int i = 0; i < target.Length; i++) target[i] = 0.2f * i;
        for (int step = 0; step < steps; step++) network.Train(input, target);
    }

    /// <summary>
    /// One model's fallback stays with that model: another one with the same optimizer type, in the same process and on
    /// the same thread, still trains compiled, before and after it.
    /// </summary>
    [Fact]
    public void AFallbackInOneModel_LeavesTheOptimizerTypeCompilingInAnother()
    {
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            using var declining = Network(unsupportedOp: true);
            using var compiling = Network(unsupportedOp: false);

            Train(declining, steps: 2);
            Assert.Equal((0, 2), (TrainingDiagnosticsConfig.FusedOptimizerHits, TrainingDiagnosticsConfig.FusedOptimizerMisses));
            Assert.Contains("this op has no compiled form", TrainingDiagnosticsConfig.LastFusedOptimizerMissReason);

            Train(compiling, steps: 2);
            Train(declining, steps: 1);
            Train(compiling, steps: 1);
            Assert.Equal((3, 3), (TrainingDiagnosticsConfig.FusedOptimizerHits, TrainingDiagnosticsConfig.FusedOptimizerMisses));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
        }
    }

    /// <summary>The build's log names each reason once, counts every eager step and stays empty for compiled ones.</summary>
    [Fact]
    public async Task ForwardDeferred_HonorsCancellationBeforeSynchronousFallback()
    {
        using var network = Network(unsupportedOp: false);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            network.ForwardDeferredAsync(new Tensor<float>(new[] { 1, 4 }), new CancellationToken(canceled: true)));
    }

    [Fact]
    public async Task TheBuildLog_SeparatesNestedBuildsAndExcludesLineSearchTrials()
    {
        var outer = EagerTrainingLog.Collect();
        Task<EagerTrainingLog> childBuild;
        using (EagerTrainingLog.Step("outer"))
        {
            childBuild = BuildSynchronously();
            using (EagerTrainingLog.Step("outer stepper")) { }
        }
        using (EagerTrainingLog.Trial())
        using (EagerTrainingLog.Step("line search")) { }
        var child = await childBuild;
        Assert.Equal(1, child.StepCount);
        Assert.Equal("child", child.Reason);
        Assert.Equal(2, outer.StepCount);
        Assert.Equal("outer; child", outer.Reason);

        static async Task<EagerTrainingLog> BuildSynchronously()
        {
            var log = EagerTrainingLog.Collect();
            using (EagerTrainingLog.Step("child"))
            using (EagerTrainingLog.Step("child stepper")) { }
            await Task.CompletedTask;
            return log;
        }
    }

    [Fact]
    public async Task TheBuildLog_CountsEagerSteps_AndNamesEachReasonOnce()
    {
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            using var declining = Network(unsupportedOp: true);
            using var compiling = Network(unsupportedOp: false);

            var compiled = await Collected(() => Train(compiling, steps: 3));
            Assert.Null(compiled.Reason);
            Assert.Equal(0, compiled.StepCount);

            var fallback = await Collected(() => Train(declining, steps: 3));
            string reason = fallback.Reason ?? throw new InvalidOperationException("The fallback was not reported.");
            Assert.Equal(3, fallback.StepCount);
            Assert.Contains("this op has no compiled form", reason);
            Assert.DoesNotContain("eager training was chosen", reason);
            Assert.DoesNotContain("; ", reason);

            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = false });
            using var chosen = Network(unsupportedOp: false);
            var turnedOff = await Collected(() => Train(chosen, steps: 2));
            Assert.Equal("eager training was chosen: compilation is turned off", turnedOff.Reason);
            Assert.Equal(2, turnedOff.StepCount);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
        }

        static async Task<EagerTrainingLog> Collected(Action train)
        {
            var log = EagerTrainingLog.Collect();
            train();
            await Task.CompletedTask;
            return log;
        }
    }
}
