using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.ActivationFunctions;
using AiDotNet.DistributedTraining;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNetTests.IntegrationTests.NeuralNetworks;

/// <summary>
/// TrainWithCustomObjective and TrainWithCustomLoss on the fused session. A model's own objective (a transducer loss,
/// a masked reconstruction) used to run on the eager tape always: 258 of the 941 model families trained that way.
/// These objectives build their per-step data inside themselves (a captured batch, a drawn count, a scale), which a
/// plan traced once would replay forever. So every replay is guarded by the objective's signature
/// (ClosureObjectiveGuard): the plan compiled for that exact signature steps, refilled with this step's data; a new
/// signature gets its own plan, which continues the optimizer. Declared host work uses the guarded eager-gradient
/// route with the same optimizer state; unexpected host reads are refused.
/// </summary>
[Collection("FusedTrainingSerial")]
public class CustomObjectiveFusedRoutingTests
{
    private const int Steps = 6;

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async System.Threading.Tasks.Task AStepThatIsCheckedOnTheTape_AdvancesRunningStateOnce(bool connected, bool verify)
    {
        await System.Threading.Tasks.Task.Yield();
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = true;
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            var optimizer = NewOptimizer();
            var input = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { 2f }));
            var weight = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { 7f }));
            var running = new Tensor<float>(new[] { 1 });
            var request = new AiDotNet.Training.FusedTrainingStepRequest<float>
            {
                Layers = Array.Empty<ITrainableLayer<float>>(),
                ExtraParameters = new[] { weight },
                Input = input,
                Target = input,
                Forward = static x => x,
                ComputeLoss = (prediction, _) =>
                {
                    running[0] += 1f;
                    var value = engine.TensorMultiplyScalar(prediction, 0.5f);
                    if (connected) value = engine.TensorAdd(value, engine.TensorMultiplyScalar(weight, 0f));
                    return engine.ReduceSum(value, null);
                },
                StepState = () => new[] { running },
                VerifyReplayAgreement = verify,
                Optimizer = optimizer,
            };

            var stepper = new AiDotNet.Training.TapeTrainingStepper<float>(new object());
            var log = AiDotNet.Training.EagerTrainingLog.Collect();
            // The second step is the first replay, which VerifyReplayAgreement checks against the eager forward.
            for (int step = 1; step <= 3; step++)
            {
                Assert.Equal(1f, stepper.Step(request));
                Assert.True(stepper.LastStepFused, stepper.Session.LastMissReason);
                Assert.Equal(1f, running[0]);
            }
            Assert.Equal(connected ? 0 : 3, log.StepsOfTrainingWithoutGradient);
            Assert.Equal(7f, weight[0]);
        }
        finally
        {
            options.EnableCompilation = saved;
        }
    }

    public enum Objective { Arguments, CapturedTarget, CapturedScale, HostRead, HostReadOnStep3, StepNoise, StepIndices, CapturedTargetHostRead }

    private sealed class DeclaredHostReadLayer : ActivationLayer<float>
    {
        internal bool ReadsOnHost { get; set; }
        internal DeclaredHostReadLayer() : base((IActivationFunction<float>)new IdentityActivation<float>()) { }
        internal override string? CompiledTrainingGraphBreakReason
            => ReadsOnHost ? "objective explicitly reads its prediction on the host" : null;
    }

    private sealed class ObjectiveNetwork : FeedForwardNeuralNetwork<float>
    {
        private readonly DeclaredHostReadLayer _hostReadLayer = new();
        internal bool ClipComponents { get; set; }
        internal int DeclaredObjectiveEvaluations { get; private set; }
        protected override double GradientValueClip => ClipComponents ? 0.01 : base.GradientValueClip;

        internal ObjectiveNetwork(AdamOptimizer<float, Tensor<float>, Tensor<float>> optimizer, ILossFunction<float>? loss = null) : base(
            new NeuralNetworkArchitecture<float>(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 6, outputSize: 2)
            {
                RandomSeed = 42
            },
            optimizer, loss ?? new MeanSquaredErrorLoss<float>())
        {
            Layers.Add(_hostReadLayer);
        }

        // Everything per step reaches the objective through its arguments.
        internal float ArgumentObjectiveStep(Tensor<float> x, Tensor<float> y)
            => TrainWithCustomObjective(x, y, (input, target) =>
                new MeanSquaredErrorLoss<float>().ComputeTapeLoss(ForwardForTraining(input), target));

        // Two loss terms, differentiated one after the other: both with a gradient of zeros, or both without a path to a weight.
        internal float SummedStep(Tensor<float> x, Tensor<float> y, bool reaches)
        {
            Tensor<float> Term() => reaches
                ? Engine.TensorMultiplyScalar(new MeanSquaredErrorLoss<float>().ComputeTapeLoss(ForwardForTraining(x), y), 0f)
                : Engine.ReduceSum(Engine.TensorMultiply(y, y), null);
            return TrainWithSummedCustomObjectives(x, y, new Func<Tensor<float>>[] { Term, Term });
        }

        // A second objective on the same optimizer: same shapes, a different loss.
        internal float SecondObjectiveStep(Tensor<float> x, Tensor<float> y)
            => TrainWithCustomObjective(x, y, (input, target) =>
                new MeanAbsoluteErrorLoss<float>().ComputeTapeLoss(ForwardForTraining(input), target));

        // The target is captured by the closure, not passed: a tensor a plan would bake at its trace.
        internal float CapturedTargetStep(Tensor<float> x, Tensor<float> capturedTarget)
            => TrainWithCustomLoss(x, prediction => new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, capturedTarget));

        // A host scalar drawn per step and captured (as SoundStream's quantizer count is): two signatures.
        internal float CapturedScaleStep(Tensor<float> x, Tensor<float> y, float scale)
            => TrainWithCustomLoss(x, prediction => Engine.TensorMultiplyScalar(
                new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, y), scale));

        // Explicitly declares the host work before requesting the training step.
        internal float HostReadStep(Tensor<float> x, Tensor<float> y)
            => WithDeclaredHostRead(() => UndeclaredHostReadStep(x, y), true);

        internal float CountedDeclaredStep(Tensor<float> x, Tensor<float> y)
            => WithDeclaredHostRead(() => TrainWithCustomLoss(x, prediction =>
            {
                DeclaredObjectiveEvaluations++;
                return new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, y);
            }), true);

        internal float UndeclaredHostReadStep(Tensor<float> x, Tensor<float> y)
            => TrainWithCustomLoss(x, prediction =>
            {
                float first = prediction[0];
                var loss = new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, y);
                return Engine.TensorMultiplyScalar(loss, first > 0 ? 1.5f : 0.5f);
            });

        private readonly Random _noise = new(7);

        // Draws fresh noise every step through CompiledStepRandom (as a VAE's reparameterization does).
        internal float NoisyTargetStep(Tensor<float> x, Tensor<float> y)
            => TrainWithCustomLoss(x, prediction =>
            {
                var noise = AiDotNet.Training.CompiledStepRandom<float>.StandardNormal(y.Shape.ToArray(), _noise);
                var noisy = Engine.TensorAdd(y, Engine.TensorMultiplyScalar(noise, 0.5f));
                return new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, noisy);
            });

        // Reads a captured, already-computed data tensor on the host and builds a constant from it (as a vocoder's
        // teacher-forcing inputs are built from its target audio): the constant differs every step.
        internal float CapturedTargetHostReadStep(Tensor<float> x, Tensor<float> capturedTarget)
            => TrainWithCustomLoss(x, prediction =>
            {
                var shifted = new Tensor<float>(capturedTarget.Shape.ToArray());
                var source = capturedTarget.ToArray();
                var span = shifted.AsWritableSpan();
                for (int i = 0; i < span.Length; i++) span[i] = source[i] > 0 ? 1f : -1f;
                return new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, shifted);
            });

        private readonly Random _rows = new(11);

        // Draws per-step row indices, then noise whose scale depends on that draw (as wav2vec 2.0's distractors depend on its
        // mask): the target rows are resampled with replacement every step, and the replay must refill both in order.
        internal float ResampledTargetStep(Tensor<float> x, Tensor<float> y)
            => TrainWithCustomObjective(x, y, (input, target) =>
            {
                int rows = target.Shape[0];
                int lastFirst = 0;
                var picks = AiDotNet.Training.CompiledStepRandom<float>.DrawData<int>(new[] { rows }, t =>
                {
                    var span = t.AsWritableSpan();
                    for (int i = 0; i < span.Length; i++) span[i] = _rows.Next(rows);
                    lastFirst = span[0];
                });
                var scale = AiDotNet.Training.CompiledStepRandom<float>.Draw(new[] { 1 }, t => t.AsWritableSpan()[0] = 0.25f * (1 + lastFirst));
                var resampled = Engine.TensorIndexSelect(target, picks, 0);
                var scaled = Engine.TensorMultiply(resampled, Engine.TensorBroadcastTo(Engine.Reshape(scale, new[] { 1, 1 }), resampled._shape));
                return new MeanSquaredErrorLoss<float>().ComputeTapeLoss(ForwardForTraining(input), scaled);
            });

        // Reads its own forward on the host only when asked (as Paraformer's sampler does on some steps).
        internal float SometimesHostReadStep(Tensor<float> x, Tensor<float> y, bool read)
            => WithDeclaredHostRead(() => TrainWithCustomLoss(x, prediction =>
            {
                var loss = new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, y);
                if (!read) return loss;
                float first = prediction[0];
                return Engine.TensorMultiplyScalar(loss, first > 0 ? 1.5f : 0.5f);
            }), read);

        private float WithDeclaredHostRead(Func<float> step, bool read)
        {
            _hostReadLayer.ReadsOnHost = read;
            try { return step(); }
            finally { _hostReadLayer.ReadsOnHost = false; }
        }

        // The declared-objective route CLAP and TensorModelTrainer use: a one-time replay check against eager.
        internal float VerifiedCapturedTargetStep(Tensor<float> x, Tensor<float> capturedTarget)
            => (float)s_trainCustomTapeStep.Invoke(this, new object?[]
            {
                x, x, new Func<Tensor<float>, Tensor<float>>(ForwardForTraining),
                new Func<Tensor<float>, Tensor<float>, Tensor<float>>((prediction, _) =>
                    new MeanSquaredErrorLoss<float>().ComputeTapeLoss(prediction, capturedTarget)),
                // sessionPerOptimizer, no closure objective, verifyReplayAgreement, no warm-up key or eager
                // fallback, and the model's gradient clip.
                null, null, true, null, true, null, null, true,
            })!;

        private static readonly MethodInfo s_trainCustomTapeStep = typeof(NeuralNetworkBase<float>).GetMethod(
            "TrainCustomTapeStep", BindingFlags.Instance | BindingFlags.NonPublic, null, new[]
            {
                typeof(Tensor<float>), typeof(Tensor<float>), typeof(Func<Tensor<float>, Tensor<float>>),
                typeof(Func<Tensor<float>, Tensor<float>, Tensor<float>>),
                typeof(IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>),
                typeof(Func<System.Collections.Generic.IReadOnlyList<Tensor<float>>>), typeof(bool),
                typeof(Func<Tensor<float>>), typeof(bool), typeof(MethodInfo), typeof(Func<float>), typeof(bool),
            }, null) ?? throw new InvalidOperationException("TrainCustomTapeStep's private overload was not found.");
    }

    /// <summary>A loss whose gradient is zero, either because it is scaled by 0 or because it never uses the prediction.</summary>
    private sealed class ZeroGradientLoss(bool reaches) : MeanSquaredErrorLoss<float>
    {
        internal bool Reaches { get; set; } = reaches;
        internal override bool KeepsResultsBetweenCalls => false;
        internal override bool ReadsTargetOnHost => false;

        public override Tensor<float> ComputeTapeLoss(Tensor<float> predicted, Tensor<float> target)
        {
            var engine = AiDotNetEngine.Current;
            return Reaches
                ? engine.TensorMultiplyScalar(base.ComputeTapeLoss(predicted, target), 0f)
                : engine.ReduceSum(engine.TensorMultiply(target, target), null);
        }
    }

    /// <summary>
    /// Compiled steps count as training without a gradient when the loss reaches no weight, and only then: a gradient of
    /// zeros that did reach the weights is a model at a minimum. The compiled plan holds zeros in both cases.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task ACompiledStep_RecordsWhetherTheLossReachesAWeight(bool reaches)
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new ObjectiveNetwork(NewOptimizer(), new ZeroGradientLoss(reaches));
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = true;
            model.Predict(Batch(0, 4, 6, 1.0));
            var log = EagerTrainingLog.Collect();
            for (int s = 0; s < Steps; s++) model.Train(Batch(s, 4, 6, 1.0), Batch(s + 100, 4, 2, 0.5));

            Assert.True(log.StepCount == 0, $"{log.StepCount} steps ran on the eager tape: {log.Reason}");
            Assert.Equal(reaches ? 0 : Steps, log.StepsOfTrainingWithoutGradient);
        }
        finally { options.EnableCompilation = saved; }
    }

    /// <summary>The answer belongs to the plan: the next plan of a model can be connected when the last one was not, or not when it was.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public async System.Threading.Tasks.Task AReplacedCompiledGradientsPlan_IsAskedAgainWhetherTheLossReachesAWeight(
        bool reachesFirst, bool readsLayerStatistics)
    {
        await System.Threading.Tasks.Task.Yield();
        var loss = new ZeroGradientLoss(reachesFirst);
        var model = new ObjectiveNetwork(NewOptimizer(), loss);
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = true;
            model.Predict(Batch(0, 4, 6, 1.0));
            foreach (bool reaches in new[] { reachesFirst, !reachesFirst })
            {
                // An optimizer without a fused kernel takes the compiled-gradients step; another one gets another plan.
                model.SetBaseTrainOptimizer(readsLayerStatistics
                    ? new ExactWriteOptimizer<float, Tensor<float>, Tensor<float>>(null,
                        new ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>> { UseAdaptiveLearningRate = false })
                    : new MuonOptimizer<float, Tensor<float>, Tensor<float>>(null,
                        new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>> { UseAdaptiveLearningRate = false }));
                loss.Reaches = reaches;
                long before = model.CompiledGradientsStepCount;
                var log = EagerTrainingLog.Collect();
                for (int s = 0; s < 2; s++) model.Train(Batch(s, 4, 6, 1.0), Batch(s + 100, 4, 2, 0.5));

                Assert.Equal(before + 2, model.CompiledGradientsStepCount);
                Assert.Equal(reaches ? 0 : 2, log.StepsOfTrainingWithoutGradient);
            }
        }
        finally { options.EnableCompilation = saved; }
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task ASummedMixedPrecisionStep_RecordsWhetherTheLossReachesAWeight(bool reaches)
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new ObjectiveNetwork(NewOptimizer());
        model.Predict(Batch(0, 4, 6, 1.0));
        model.EnableMixedPrecision();
        var log = EagerTrainingLog.Collect();
        for (int s = 0; s < 2; s++) model.SummedStep(Batch(s, 4, 6, 1.0), Batch(s + 100, 4, 2, 0.5), reaches);

        Assert.Equal(reaches ? 0 : 2, log.StepsOfTrainingWithoutGradient);
    }

    public enum SplitRoute { Compiled, Eager, ByBatchSize, Streaming, StreamingMixedPrecision }

    /// <summary>Accumulated and weight-streaming steps record it as well, compiled or not.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(SplitRoute.Compiled, true)]
    [InlineData(SplitRoute.Compiled, false)]
    [InlineData(SplitRoute.Eager, true)]
    [InlineData(SplitRoute.Eager, false)]
    [InlineData(SplitRoute.ByBatchSize, true)]
    [InlineData(SplitRoute.ByBatchSize, false)]
    [InlineData(SplitRoute.Streaming, true)]
    [InlineData(SplitRoute.Streaming, false)]
    [InlineData(SplitRoute.StreamingMixedPrecision, true)]
    [InlineData(SplitRoute.StreamingMixedPrecision, false)]
    public async System.Threading.Tasks.Task AnAccumulatedOrStreamedStep_RecordsWhetherTheLossReachesAWeight(SplitRoute route, bool reaches)
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new ObjectiveNetwork(NewOptimizer(), new ZeroGradientLoss(reaches));
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = route == SplitRoute.Compiled;
            model.Predict(Batch(0, 4, 6, 1.0));
            if (route is SplitRoute.Streaming or SplitRoute.StreamingMixedPrecision) model.StreamingTraining = StreamingTrainingMode.ForceOn;
            if (route == SplitRoute.StreamingMixedPrecision) model.EnableMixedPrecision();
            var log = EagerTrainingLog.Collect();
            for (int s = 0; s < 2; s++)
            {
                var (x, y) = (Batch(s, 4, 6, 1.0), Batch(s + 100, 4, 2, 0.5));
                if (route is SplitRoute.Compiled or SplitRoute.Eager)
                    model.TrainWithTapeAccumulated(new[] { (x, y), (Batch(s + 50, 4, 6, 1.0), y) });
                else if (route == SplitRoute.ByBatchSize) model.TrainWithGradientAccumulation(x, y, 2);
                else model.Train(x, y);
            }

            Assert.Equal(route == SplitRoute.Compiled ? 4 : 0, model.CompiledAccumulationMicroBatches);
            Assert.Equal(reaches ? 0 : 2, log.StepsOfTrainingWithoutGradient);
        }
        finally { options.EnableCompilation = saved; }
    }

    /// <summary>
    /// One rank whose loss reaches a weight is enough, and every rank records the same answer. The gradients are zero in every
    /// case, and a compiled plan holds zeros for a weight its loss does not reach as well.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public async System.Threading.Tasks.Task DistributedSteps_AgreeOnWhetherTheLossReachesAWeight(bool reachesOnTheSecondRank, bool compiled)
    {
        await System.Threading.Tasks.Task.Yield();
        string session = "reach_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2).Select(r => new InMemoryCommunicationBackend<float>(r, 2, session)).ToArray();
        try
        {
            var ranks = Enumerable.Range(0, 2).Select(rank => System.Threading.Tasks.Task.Run(() =>
            {
                backends[rank].Initialize();
                using var coordinator = new DistributedTapeCoordinator<float>(backends[rank], DistributedStrategy.DDP);
                bool reaches = rank == 1 && reachesOnTheSecondRank;
                var model = new ObjectiveNetwork(NewOptimizer(), new ZeroGradientLoss(reaches));
                model.Predict(Batch(0, 4, 6, 1.0));
                model.DistributedCoordinator = coordinator;
                var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
                bool saved = options.EnableCompilation;
                try
                {
                    options.EnableCompilation = compiled;
                    var log = EagerTrainingLog.Collect();
                    for (int s = 0; s < 2; s++)
                    {
                        var (x, y) = (Batch(s, 4, 6, 1.0), Batch(s + 100, 4, 2, 0.5));
                        if (compiled) model.Train(x, y);
                        else model.SummedStep(x, y, reaches);
                    }

                    Assert.True(!compiled || log.StepCount == 0, $"{log.StepCount} steps ran on the eager tape: {log.Reason}");
                    return log.StepsOfTrainingWithoutGradient;
                }
                finally
                {
                    options.EnableCompilation = saved;
                    model.DistributedCoordinator = null;
                }
            })).ToArray();
            int[] withoutGradient = await System.Threading.Tasks.Task.WhenAll(ranks);
            int expected = reachesOnTheSecondRank ? 0 : 2;
            Assert.Equal(new[] { expected, expected }, withoutGradient);
        }
        finally
        {
            foreach (var backend in backends)
            {
                try { if (backend.IsInitialized) backend.Shutdown(); } catch (InvalidOperationException) { }
            }
        }
    }

    private static Tensor<float> Batch(int step, int rows, int cols, double scale)
    {
        var t = new Tensor<float>(new[] { rows, cols });
        for (int i = 0; i < t.Length; i++) t[i] = (float)(Math.Sin(0.7 * i + 1.3 * step) * scale);
        return t;
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> NewOptimizer(bool warmup = false)
        => new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            UseAdaptiveLearningRate = false,
            LearningRateScheduler = warmup ? new AiDotNet.LearningRateSchedulers.LinearWarmupScheduler(0.01, 4, 20) : null,
            SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerBatch,
        });

    private static (Vector<float> Parameters, ObjectiveNetwork Model) Train(bool compiled, Objective objective, Vector<float>? init,
        bool verified = false, double targetScale = 0.5, bool reuseBuffers = false, bool warmup = false)
    {
        var model = new ObjectiveNetwork(NewOptimizer(warmup));
        if (init is not null) model.UpdateParameters(init);
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = compiled;
            Tensor<float>? sharedX = null, sharedY = null;
            for (int s = 0; s < Steps; s++)
            {
                var x = Batch(s, 4, 6, 1.0);
                var y = Batch(s + 100, 4, 2, targetScale);   // a different target every step
                if (reuseBuffers)
                {
                    // One input and one target tensor for the whole run, refilled in place, as a data loader does.
                    sharedX ??= x;
                    sharedY ??= y;
                    sharedX.CopyFromArray(x.ToArray());
                    sharedY.CopyFromArray(y.ToArray());
                    x = sharedX;
                    y = sharedY;
                }
                if (verified) model.VerifiedCapturedTargetStep(x, y);
                else switch (objective)
                {
                    case Objective.Arguments: model.ArgumentObjectiveStep(x, y); break;
                    case Objective.CapturedTarget: model.CapturedTargetStep(x, y); break;
                    case Objective.CapturedScale: model.CapturedScaleStep(x, y, s % 3 == 0 ? 2f : 0.5f); break;
                    case Objective.HostRead: model.HostReadStep(x, y); break;
                    case Objective.HostReadOnStep3: model.SometimesHostReadStep(x, y, read: s == 3); break;
                    case Objective.StepNoise: model.NoisyTargetStep(x, y); break;
                    case Objective.StepIndices: model.ResampledTargetStep(x, y); break;
                    case Objective.CapturedTargetHostRead: model.CapturedTargetHostReadStep(x, y); break;
                }
            }
            return (model.GetParameters(), model);
        }
        finally
        {
            options.EnableCompilation = saved;
        }
    }

    private static double MaxAbsDifference(Vector<float> a, Vector<float> b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs((double)a[i] - b[i]));
        return max;
    }

    private static (ObjectiveNetwork Fused, double Divergence) FusedVersusEager(Objective objective, bool verified = false,
        double targetScale = 0.5, bool reuseBuffers = false, bool warmup = false, double initScale = 1.0)
    {
        var init = Train(compiled: false, objective, init: null, verified, targetScale, reuseBuffers, warmup).Model.GetParameters();
        for (int i = 0; i < init.Length; i++) init[i] *= (float)initScale;
        var eager = Train(compiled: false, objective, init, verified, targetScale, reuseBuffers, warmup);
        var fused = Train(compiled: true, objective, init, verified, targetScale, reuseBuffers, warmup);
        Assert.Equal(0, eager.Model.CustomFusedStepCount);   // compilation off: every step eager
        Assert.True(MaxAbsDifference(eager.Parameters, init) > 1e-3 * initScale, "training did not move the parameters.");
        return (fused.Model, MaxAbsDifference(fused.Parameters, eager.Parameters));
    }

    [Theory(Timeout = 120000)]
    [InlineData(Objective.Arguments)]
    [InlineData(Objective.CapturedTarget)]
    [InlineData(Objective.CapturedScale)]
    [InlineData(Objective.StepNoise)]
    [InlineData(Objective.StepIndices)]
    public async System.Threading.Tasks.Task AGuardedObjective_TrainsFused_AndMatchesEager(Objective objective)
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var (fused, divergence) = FusedVersusEager(objective);
        Assert.True(fused.ObjectiveSessionCommitted, $"{objective}: the custom objective did not commit a fused plan: "
            + (fused.LastObjectiveMissReason ?? "no reason recorded"));
        Assert.Equal(Steps, fused.CustomFusedStepCount);
        Assert.True(divergence < 1e-4, $"{objective}: fused diverged from eager by {divergence:E3}");
    }

    // A constant built on the host from a captured data tensor changes with the data: whether the step fuses or not,
    // the parameters must follow the eager tape.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AConstantBuiltFromCapturedData_FollowsTheData_FusedOrNot()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var (fused, divergence) = FusedVersusEager(Objective.CapturedTargetHostRead);
        Assert.True(divergence < 1e-4, $"a constant built from captured data diverged from eager by {divergence:E3} "
            + "(fused steps " + fused.CustomFusedStepCount + ", " + (fused.LastObjectiveMissReason ?? "no reason") + ")");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AnObjectiveThatReadsItsOwnValues_TrainsEagerly_AndMatchesEager()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var (fused, divergence) = FusedVersusEager(Objective.HostRead);
        Assert.False(fused.ObjectiveSessionCommitted, "a host-reading objective was replayed from a compiled plan.");
        Assert.True(divergence < 1e-4, $"a host-reading objective diverged from eager by {divergence:E3} "
            + "(" + (fused.LastObjectiveMissReason ?? "no reason") + ")");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AnUndeclaredHostRead_AfterFusedTraining_IsRefusedBeforeUpdatingParameters()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool previous = options.EnableCompilation;
        try
        {
            options.EnableCompilation = true;
            var model = new ObjectiveNetwork(NewOptimizer());
            var x = Batch(0, 4, 6, 1.0);
            var y = Batch(100, 4, 2, 0.5);
            model.ArgumentObjectiveStep(x, y);
            Assert.Equal(1, model.CustomFusedStepCount);
            var before = model.GetParameters().ToArray();

            var error = Assert.Throws<InvalidOperationException>(() => model.UndeclaredHostReadStep(x, y));

            Assert.Contains("objective reads", error.ToString());
            Assert.Equal(before, model.GetParameters().ToArray());
            Assert.Equal(0, model.CustomOutsidePlanStepCount);
        }
        finally { options.EnableCompilation = previous; }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ADeclaredBreak_WithNewModelValueClipping_IsRefusedBeforeItsObjective()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool previous = options.EnableCompilation;
        try
        {
            options.EnableCompilation = true;
            using var model = new ObjectiveNetwork(NewOptimizer());
            var x = Batch(0, 4, 6, 1.0);
            var y = Batch(100, 4, 2, 0.5);
            model.ArgumentObjectiveStep(x, y);
            Assert.True(model.ObjectiveSessionCommitted);
            var before = model.GetParameters().ToArray();
            model.ClipComponents = true;

            var error = Assert.Throws<InvalidOperationException>(() => model.CountedDeclaredStep(x, y));

            Assert.Contains("clips model gradients by value", error.ToString());
            Assert.Equal(0, model.DeclaredObjectiveEvaluations);
            Assert.Equal(before, model.GetParameters().ToArray());
            Assert.True(model.ObjectiveSessionCommitted);
            Assert.Equal(1, model.CustomFusedStepCount);
            Assert.Equal(0, model.CustomOutsidePlanStepCount);
            Assert.Equal(0, model.CustomEagerStepCount);
            model.ClipComponents = false;
            model.CountedDeclaredStep(x, y);
            Assert.Equal(1, model.DeclaredObjectiveEvaluations);
            Assert.Equal(1, model.CustomOutsidePlanStepCount);
            Assert.True(model.ObjectiveSessionCommitted);
        }
        finally { options.EnableCompilation = previous; }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AStepNoPlanCanReplay_AfterFusedSteps_RunsThroughThePlansOptimizer()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        // Steps 0-2 commit and replay the plan; step 3 reads its forward on the host, which no plan can replay. The
        // plan's moments cannot move to the eager optimizer, so that step used to throw. The eager tape now takes its
        // gradients and the plan's own optimizer applies them, and steps 4-5 replay the plan again: the run matches
        // pure eager.
        var (fused, divergence) = FusedVersusEager(Objective.HostReadOnStep3);
        Assert.True(fused.ObjectiveSessionCommitted, "the objective did not stay on its fused plan: "
            + (fused.LastObjectiveMissReason ?? "no reason recorded"));
        Assert.Equal(1, fused.CustomOutsidePlanStepCount);
        Assert.Equal(Steps - 1, fused.CustomFusedStepCount);
        Assert.Equal(0, fused.CustomEagerStepCount);
        Assert.True(divergence < 1e-4, $"the run with a step outside the plan diverged from eager by {divergence:E3}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AReplayCheckThatFails_RedoesTheTracedStep_AndMatchesEager()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var (fused, divergence) = FusedVersusEager(Objective.CapturedTarget, verified: true);

        // The plan baked the first step's target; its first replay on a new target disagreed with the eager forward,
        // so both fused updates were undone and the traced step redone eagerly, with the optimizer back at its
        // pre-trace position: without that redo this run ended 6e-2 from pure eager (Adam's first-step moments lived
        // in the dropped plan).
        Assert.False(fused.ObjectiveSessionCommitted, "a closure-captured target was replayed from the trace.");
        string reason = fused.LastObjectiveMissReason ?? "";
        Assert.Contains("disagrees with the eager forward", reason);
        Assert.Contains("traced step was redone on the eager tape", reason);
        Assert.True(divergence < 1e-4, $"a baked-target run diverged from eager by {divergence:E3}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AReplayCheckThatFails_IsCaughtWhenTheLossIsSmall()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        // Targets of magnitude 1e-2 and a network that starts near zero output give losses around 1e-4. The replay
        // check compared losses with an absolute floor of 1e-3, so every such disagreement passed, the plan that had
        // frozen the first step's target was committed, and the run trained on that one target throughout.
        var (fused, divergence) = FusedVersusEager(Objective.CapturedTarget, verified: true, targetScale: 0.01, initScale: 0.01);
        Assert.False(fused.ObjectiveSessionCommitted, "a closure-captured target was replayed from the trace.");
        Assert.Contains("disagrees with the eager forward", fused.LastObjectiveMissReason ?? "");
        Assert.True(divergence < 1e-4, $"a baked-target run with small losses diverged from eager by {divergence:E3}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ACapturedTarget_TrainsFused_WhenTheLossIsSmall()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        // The guard compares the objective's signature and refills its data, so the loss magnitude does not enter.
        var (fused, divergence) = FusedVersusEager(Objective.CapturedTarget, targetScale: 0.01, initScale: 0.01);
        Assert.True(fused.ObjectiveSessionCommitted, "the custom objective did not commit a fused plan: "
            + (fused.LastObjectiveMissReason ?? "no reason recorded"));
        Assert.True(divergence < 1e-4, $"a captured-target run with small losses diverged from eager by {divergence:E3}");
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async System.Threading.Tasks.Task ACapturedTarget_InBuffersRefilledInPlace_StillMatchesEager(bool verified)
    {
        await System.Threading.Tasks.Task.CompletedTask;
        // The caller keeps one input and one target tensor and refills them every step: whether the plan reads the
        // captured tensor live or the run goes back to the eager tape, every step must train on that step's data.
        var (_, divergence) = FusedVersusEager(Objective.CapturedTarget, verified, reuseBuffers: true);
        Assert.True(divergence < 1e-4, $"a captured-target run on refilled buffers diverged from eager by {divergence:E3}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AnObjectiveOnAWarmupSchedule_TrainsFused_AndMatchesEager()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        // The rate changes on every one of these steps (a four-step linear warm-up, then decay): the fused custom
        // objective has to follow the schedule step for step, as the eager one does.
        var (fused, divergence) = FusedVersusEager(Objective.Arguments, warmup: true);
        Assert.True(fused.ObjectiveSessionCommitted, "the custom objective did not commit a fused plan: "
            + (fused.LastObjectiveMissReason ?? "no reason recorded"));
        Assert.True(divergence < 1e-4, $"a fused custom objective on a warm-up schedule diverged from eager by {divergence:E3}");
    }

    private static (Vector<float> Parameters, ObjectiveNetwork Model) TrainTwoObjectives(bool compiled, Vector<float>? init,
        bool switchObjective = true)
    {
        var model = new ObjectiveNetwork(NewOptimizer());
        if (init is not null) model.UpdateParameters(init);
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = compiled;
            for (int s = 0; s < Steps; s++)
            {
                var x = Batch(s, 4, 6, 1.0);
                var y = Batch(s + 100, 4, 2, 0.5);
                // The first objective long enough to trace and replay; then the second.
                if (s < 3 || !switchObjective) model.ArgumentObjectiveStep(x, y);
                else model.SecondObjectiveStep(x, y);
            }
            return (model.GetParameters(), model);
        }
        finally
        {
            options.EnableCompilation = saved;
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ASecondObjectiveOnTheSameOptimizer_GetsItsOwnPlan_AndMatchesEager()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        // Both objectives share the optimizer, so they share its session. The plan traced for the first objective (mean
        // squared error) used to be replayed for the second (mean absolute error): the last three steps trained the
        // first objective again. The second objective signs differently, so it gets its own plan, which continues the
        // optimizer from the first.
        var init = TrainTwoObjectives(compiled: false, init: null).Model.GetParameters();
        var eager = TrainTwoObjectives(compiled: false, init);
        var switched = TrainTwoObjectives(compiled: true, init);
        var firstOnly = TrainTwoObjectives(compiled: true, init, switchObjective: false);

        Assert.True(switched.Model.ObjectiveSessionCommitted, "the two objectives did not train fused: "
            + (switched.Model.LastObjectiveMissReason ?? "no reason recorded"));
        Assert.Equal(Steps, switched.Model.CustomFusedStepCount);
        double divergence = MaxAbsDifference(switched.Parameters, eager.Parameters);
        Assert.True(divergence < 1e-4, $"two objectives on one optimizer diverged from eager by {divergence:E3}");
        double difference = MaxAbsDifference(switched.Parameters, firstOnly.Parameters);
        Assert.True(difference > 1e-3, $"the second objective's steps trained the first objective (difference {difference:E3}).");
    }
    // Two optimizers each train half of the weights and read the other half, as a GAN's steps do. The weights share
    // their storage with a copy when the plans are built; the plans must still read every update of the other half.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task AlternatingObjectivesOfAClonedModel_ReadEachOthersUpdates()
    {
        await System.Threading.Tasks.Task.Yield();
        var source = new FeedForwardNeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: 6, outputSize: 2) { RandomSeed = 42 });
        source.Predict(Batch(0, 4, 6, 1.0));
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;

        (float[] Weights, bool Committed) TrainClone(bool compiled)
        {
            options.EnableCompilation = compiled;
            var model = Assert.IsType<FeedForwardNeuralNetwork<float>>(source.Clone());
            Assert.Contains(model.CollectModelTrainableTensors(), weight => weight.HasPendingCopyOnWritePeer);
            var optimizers = new[] { NewOptimizer(), NewOptimizer() };
            model.SetTrainingMode(true);
            for (int s = 0; s < Steps; s++)
                for (int half = 0; half < 2; half++)
                {
                    int trained = half;
                    model.TrainObjectiveFused(Batch(s, 4, 6, 1.0),
                        input => new MeanSquaredErrorLoss<float>().ComputeTapeLoss(model.ForwardForTraining(input), new Tensor<float>(new[] { 4, 2 })),
                        optimizers[half],
                        () => model.CollectModelTrainableTensors().Where((_, i) => i / 2 % 2 == trained).ToArray(),
                        sessionPerOptimizer: true);
                }

            return (model.GetParameters().ToArray(), model.ObjectiveSessionCommitted);
        }

        try
        {
            var before = source.GetParameters().ToArray();
            var eager = TrainClone(compiled: false);
            var fused = TrainClone(compiled: true);

            Assert.True(fused.Committed, "the objectives did not train fused.");
            Assert.True(eager.Weights.Zip(before, (a, b) => Math.Abs(a - b)).Max() > 1e-3, "training did not move the parameters.");
            Assert.True(eager.Weights.Zip(fused.Weights, (a, b) => Math.Abs(a - b)).Max() < 1e-4, "fused training diverged from eager.");
            Assert.Equal(before, source.GetParameters().ToArray());
        }
        finally { options.EnableCompilation = saved; }
    }
}
