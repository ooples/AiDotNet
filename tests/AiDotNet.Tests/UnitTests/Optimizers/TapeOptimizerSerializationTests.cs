using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

public class TapeOptimizerSerializationTests
{
    [Theory]
    [InlineData(39_999, 0.0001)]
    [InlineData(40_000, 0.00005)]
    [InlineData(80_000, 0.000025)]
    public void AdamWSerializeDeserialize_RestoresStepSchedulerAtDecayBoundaries(
        int step,
        double expectedLearningRate)
    {
        var scheduler = new StepLRScheduler(0.0001, 40_000, 0.5);
        var schedulerState = scheduler.GetState();
        schedulerState["current_step"] = step;
        schedulerState["current_lr"] = scheduler.GetLearningRateAtStep(step);
        scheduler.LoadState(schedulerState);

        var source = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0,
                LearningRateScheduler = scheduler,
                SchedulerStepMode = SchedulerStepMode.StepPerBatch
            }));

        var restored = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0,
                // Deliberately wrong recipe and cadence: deserialization must use the checkpoint,
                // not retain same-typed constructor state from the restore target.
                LearningRateScheduler = new StepLRScheduler(0.01, 2, 0.9),
                SchedulerStepMode = SchedulerStepMode.StepPerEpoch
            }));

        restored.Deserialize(source.Serialize());

        var restoredScheduler = Assert.IsType<StepLRScheduler>(restored.LearningRateScheduler);
        Assert.Equal(step, restoredScheduler.CurrentStep);
        Assert.Equal(40_000, restoredScheduler.StepSize);
        Assert.Equal(0.5, restoredScheduler.Gamma, 12);
        Assert.Equal(expectedLearningRate, restoredScheduler.CurrentLearningRate, 12);
        Assert.Equal(expectedLearningRate, restoredScheduler.GetLearningRateAtStep(step), 12);
        Assert.Equal(SchedulerStepMode.StepPerBatch, restored.SchedulerStepMode);
        Assert.Equal(scheduler.GetLearningRateAtStep(step + 1), restored.StepScheduler(), 12);
    }

    [Fact]
    public void AdamWSerializeDeserialize_ReconstructsOneCycleSchedulerOnFreshOptimizer()
    {
        var scheduler = new OneCycleLRScheduler(
            maxLearningRate: 0.01,
            totalSteps: 20,
            pctStart: 0.25,
            divFactor: 10.0,
            finalDivFactor: 100.0,
            annealStrategy: OneCycleLRScheduler.AnnealingStrategy.Linear);
        for (int i = 0; i < 7; i++)
            scheduler.Step();

        var source = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0,
                LearningRateScheduler = scheduler,
                SchedulerStepMode = SchedulerStepMode.StepPerBatch
            }));
        var restored = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0
            }));

        restored.Deserialize(source.Serialize());

        var restoredScheduler = Assert.IsType<OneCycleLRScheduler>(restored.LearningRateScheduler);
        Assert.Equal(0.01, restoredScheduler.MaxLearningRate, 12);
        Assert.Equal(20, restoredScheduler.TotalSteps);
        Assert.Equal(0.25, restoredScheduler.PctStart, 12);
        Assert.Equal(scheduler.CurrentStep, restoredScheduler.CurrentStep);
        Assert.Equal(scheduler.CurrentLearningRate, restoredScheduler.CurrentLearningRate, 12);
        Assert.Equal(
            scheduler.GetLearningRateAtStep(scheduler.CurrentStep + 1),
            restored.StepScheduler(),
            12);
    }

    public static IEnumerable<object[]> CheckpointSupportedBuiltInSchedulers()
    {
        yield return ["Constant", (Func<ILearningRateScheduler>)(() => new ConstantLRScheduler(0.01))];
        yield return ["Step", (Func<ILearningRateScheduler>)(() => new StepLRScheduler(0.01, 3, 0.5))];
        yield return ["Exponential", (Func<ILearningRateScheduler>)(() => new ExponentialLRScheduler(0.01, 0.9))];
        yield return ["Cosine", (Func<ILearningRateScheduler>)(() => new CosineAnnealingLRScheduler(0.01, 12, 0.0001))];
        yield return ["WarmRestarts", (Func<ILearningRateScheduler>)(() => new CosineAnnealingWarmRestartsScheduler(0.01, 4, 2, 0.0001))];
        yield return ["Cyclic", (Func<ILearningRateScheduler>)(() => new CyclicLRScheduler(0.001, 0.01, 2, 3, CyclicLRScheduler.CyclicMode.Triangular2, 0.9))];
        yield return ["LinearWarmup", (Func<ILearningRateScheduler>)(() => new LinearWarmupScheduler(0.01, 2, 10, 0.001, LinearWarmupScheduler.DecayMode.Cosine, 0.0001))];
        yield return ["MultiStep", (Func<ILearningRateScheduler>)(() => new MultiStepLRScheduler(0.01, [2, 5], 0.5, 0.0001))];
        yield return ["Noam", (Func<ILearningRateScheduler>)(() => new NoamSchedule(16, 4, 0.75))];
        yield return ["NoamHold", (Func<ILearningRateScheduler>)(() => new NoamHoldAnnealingScheduler(0.01, 2, 3, 1.0))];
        yield return ["OneCycle", (Func<ILearningRateScheduler>)(() => new OneCycleLRScheduler(0.01, 12, 0.25, 10.0, 100.0, OneCycleLRScheduler.AnnealingStrategy.Linear))];
        yield return ["Polynomial", (Func<ILearningRateScheduler>)(() => new PolynomialLRScheduler(0.01, 12, 2.0, 0.0001))];
        yield return ["Plateau", (Func<ILearningRateScheduler>)(() => new ReduceOnPlateauScheduler(0.01, 0.5, 2, 0.001, ReduceOnPlateauScheduler.ThresholdMode.Absolute, 1, ReduceOnPlateauScheduler.Mode.Min, 0.0001))];
        yield return ["AdaptiveFitness", (Func<ILearningRateScheduler>)(() => new AdaptiveFitnessScheduler(0.01, 0.8, 0.0001, 0.1, higherIsBetter: true))];
        yield return ["Sequential", (Func<ILearningRateScheduler>)(() => new SequentialLRScheduler(
            [new LinearWarmupScheduler(0.01, 1), new ExponentialLRScheduler(0.01, 0.9)],
            [2]))];
    }

    [Theory]
    [MemberData(nameof(CheckpointSupportedBuiltInSchedulers))]
    public void AdamWSerializeDeserialize_ReconstructsEveryCheckpointSupportedBuiltIn(
        string schedulerName,
        Func<ILearningRateScheduler> schedulerFactory)
    {
        var scheduler = schedulerFactory();
        bool metricDriven = scheduler is AdaptiveFitnessScheduler or ReduceOnPlateauScheduler;

        void Advance(ILearningRateScheduler candidate)
        {
            if (metricDriven)
                candidate.Step(1.0);
            else
                candidate.Step();
        }

        for (int i = 0; i < 5; i++)
            Advance(scheduler);

        var source = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0,
                LearningRateScheduler = scheduler
            }));
        var restored = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0
            }));

        restored.Deserialize(source.Serialize());

        Assert.NotNull(restored.LearningRateScheduler);
        Assert.True(
            scheduler.GetType() == restored.LearningRateScheduler.GetType(),
            $"{schedulerName} restored as {restored.LearningRateScheduler.GetType().Name}.");
        Assert.Equal(scheduler.CurrentStep, restored.LearningRateScheduler.CurrentStep);
        Assert.Equal(
            scheduler.CurrentLearningRate,
            restored.LearningRateScheduler.CurrentLearningRate,
            12);

        // Exercise enough of each schedule to cross warmups, milestones, cooldowns,
        // and restart boundaries. A missing immutable recipe value must diverge here.
        for (int i = 0; i < 10; i++)
        {
            Advance(scheduler);
            Advance(restored.LearningRateScheduler);
            Assert.Equal(scheduler.CurrentStep, restored.LearningRateScheduler.CurrentStep);
            Assert.Equal(
                scheduler.CurrentLearningRate,
                restored.LearningRateScheduler.CurrentLearningRate,
                12);
        }
    }

    [Fact]
    public void AdamWSerialize_RejectsLambdaSchedulerWithoutPortableRecipe()
    {
        var source = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0,
                LearningRateScheduler = new LambdaLRScheduler(0.01, step => 1.0 / (step + 1)),
            }));

        var exception = Assert.Throws<NotSupportedException>(() => source.Serialize());
        Assert.Contains("delegates do not have a serializable reconstruction recipe", exception.Message);
    }

    public static IEnumerable<object[]> StatefulTapeOptimizers()
    {
#pragma warning disable CS8625
        yield return new object[] { "Adam", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { UseAMSGrad = false }))) };
        yield return new object[] { "AdamAMSGrad", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { UseAMSGrad = true }))) };
        yield return new object[] { "AdamW", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = 0.0 }))) };
        yield return new object[] { "Adam8Bit", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new Adam8BitOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new Adam8BitOptimizerOptions<double, Tensor<double>, Tensor<double>> { Min8BitSize = 0, BlockSize = 2, CompressBothMoments = true, QuantizationPercentile = 100.0, UseStochasticRounding = false, UseBFloat16MomentStorage = false }))) };
        // Default Min8BitSize: these small parameters take the full-precision moment layout.
        yield return new object[] { "Adam8BitBelowMin8BitSize", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new Adam8BitOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new Adam8BitOptimizerOptions<double, Tensor<double>, Tensor<double>> { BlockSize = 2, CompressBothMoments = true }))) };
        yield return new object[] { "AMSGrad", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new AMSGradOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new AMSGradOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "AdaMax", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new AdaMaxOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new AdaMaxOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "AdaDelta", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new AdaDeltaOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new AdaDeltaOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "Adagrad", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new AdagradOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new AdagradOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "ASGD", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new ASGDOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new ASGDOptimizerOptions<double, Tensor<double>, Tensor<double>> { T0 = 0 }))) };
        yield return new object[] { "RAdam", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new RAdamOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new RAdamOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "QHAdam", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new QHAdamOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new QHAdamOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "Rprop", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new RpropOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new RpropOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "FTRL", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new FTRLOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new FTRLOptimizerOptions<double, Tensor<double>, Tensor<double>> { Alpha = 0.01, Lambda1 = 0.0, Lambda2 = 0.0 }))) };
        yield return new object[] { "LAMB", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new LAMBOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new LAMBOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = 0.0 }))) };
        yield return new object[] { "LARS", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new LARSOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new LARSOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = 0.0 }))) };
        yield return new object[] { "Lion", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new LionOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new LionOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = 0.0 }))) };
        yield return new object[] { "Momentum", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new MomentumOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "Nadam", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new NadamOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new NadamOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "Nesterov", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new NesterovAcceleratedGradientOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new NesterovAcceleratedGradientOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[] { "RMSProp", (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() => new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null, Common(new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>()))) };
        yield return new object[]
        {
            "RMSProp-CenteredMomentum",
            (Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>)(() =>
                new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(
                    null,
                    Common(new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    {
                        Centered = true,
                        InitialMomentum = 0.9,
                        UseAdaptiveMomentum = false
                    })))
        };
#pragma warning restore CS8625
    }

    [Theory]
    [MemberData(nameof(StatefulTapeOptimizers))]
    public void SerializeDeserialize_RestoresTapeStateForFreshParameterReferences(
        string optimizerName,
        Func<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>> optimizerFactory)
    {
        var uninterrupted = optimizerFactory();
        var checkpointSource = optimizerFactory();
        var restored = optimizerFactory();

        var uninterruptedParameters = CreateParameters();
        var checkpointParameters = CreateParameters();

        Step(uninterrupted, uninterruptedParameters, CreateFirstGradients(uninterruptedParameters));
        Step(checkpointSource, checkpointParameters, CreateFirstGradients(checkpointParameters));

        byte[] optimizerState = checkpointSource.Serialize();
        restored.Deserialize(optimizerState);

        var restoredParameters = CloneParameters(checkpointParameters);

        Step(uninterrupted, uninterruptedParameters, CreateSecondGradients(uninterruptedParameters));
        Step(restored, restoredParameters, CreateSecondGradients(restoredParameters));

        AssertParametersEqual(optimizerName, uninterruptedParameters, restoredParameters);

        AssertAsgdAverageRestored(optimizerName, uninterrupted, uninterruptedParameters, restored, restoredParameters);
    }

    /// <summary>
    /// ASGD's averaged iterate is state the updated parameters cannot reveal, so it needs its own check.
    /// </summary>
    /// <remarks>
    /// The parameter comparison above passes whether or not <c>_tapeAx</c> survived the round trip: the
    /// running average is written but never read back into the parameters, so a restore that dropped it
    /// would look identical. It is the value <c>GetAveragedParameters</c> hands back as the solution,
    /// which is the whole point of Polyak-Ruppert averaging, so a silent reset would surface only as a
    /// worse final model.
    /// </remarks>
    private static void AssertAsgdAverageRestored(
        string optimizerName,
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> uninterrupted,
        Tensor<double>[] uninterruptedParameters,
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> restored,
        Tensor<double>[] restoredParameters)
    {
        if (uninterrupted is not ASGDOptimizer<double, Tensor<double>, Tensor<double>> uninterruptedAsgd
            || restored is not ASGDOptimizer<double, Tensor<double>, Tensor<double>> restoredAsgd)
        {
            return;
        }

        for (int p = 0; p < uninterruptedParameters.Length; p++)
        {
            var expected = uninterruptedAsgd.GetTapeAveragedParameterForTests(uninterruptedParameters[p]);
            var actual = restoredAsgd.GetTapeAveragedParameterForTests(restoredParameters[p]);

            Assert.NotNull(expected);
            Assert.NotNull(actual);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-12,
                    $"{optimizerName} restored a different averaged iterate at parameter {p} index {i}: " +
                    $"expected {expected[i]:R}, actual {actual[i]:R}.");
            }
        }
    }

    [Fact]
    public void Adam8BitDeserialize_LegacyPayloadWithoutTapeHeader_ColdStartsTapeState()
    {
        var optimizer = CreateAdam8BitOptimizer();
        byte[] legacyPayload = StripAdam8BitTapePayload(optimizer.Serialize());
        var restored = CreateAdam8BitOptimizer();

        var exception = Record.Exception(() => restored.Deserialize(legacyPayload));

        Assert.Null(exception);
        var parameters = CreateParameters();
        var before = CloneParameters(parameters);
        Step(restored, parameters, CreateFirstGradients(parameters));

        // The cold-started tape state must drive a real parameter update — otherwise this test would
        // pass even if Deserialize left the optimizer in a state where Step is a silent no-op.
        bool anyChanged = false;
        for (int p = 0; p < parameters.Length && !anyChanged; p++)
        {
            var after = parameters[p].AsSpan();
            var prior = before[p].AsSpan();
            for (int i = 0; i < after.Length; i++)
            {
                if (after[i] != prior[i]) { anyChanged = true; break; }
            }
        }
        Assert.True(anyChanged, "Cold-started tape state must update parameters on Step, not no-op.");
    }

    private sealed class MomentumOfARelease : MomentumOptimizer<double, Tensor<double>, Tensor<double>>
    {
        private readonly bool _savesFlatState;

        public MomentumOfARelease(bool savesFlatState)
            : base(null, new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>>()) => _savesFlatState = savesFlatState;

        protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<double> state)
        {
            base.RegisterState(state);
            if (_savesFlatState)
                state.Declare("MomentumOptimizer._velocity", () => new Vector<double>(new[] { 7.0, 8.0, 9.0 }), _ => { });
        }
    }

    private sealed class NadamOfARelease : NadamOptimizer<double, Tensor<double>, Tensor<double>>
    {
        private readonly bool _savesFlatState;

        public NadamOfARelease(bool savesFlatState)
            : base(null, new NadamOptimizerOptions<double, Tensor<double>, Tensor<double>>()) => _savesFlatState = savesFlatState;

        protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<double> state)
        {
            base.RegisterState(state);
            if (!_savesFlatState) return;
            state.Declare("NadamOptimizer._m", () => new Vector<double>(new[] { 7.0, 8.0, 9.0 }), _ => { });
            state.DeclareInt32("NadamOptimizer._t", () => 5, _ => { });
        }
    }

    /// <summary>
    /// Checkpoints of earlier releases also hold the state of the flat-vector update. They still load: that part is
    /// ignored and the next step is the one the saved run would have taken. Momentum has no declared state left at all.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Deserialize_CheckpointWithFlatVectorState_IgnoresThatPart(bool nadam)
    {
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> Create(bool old) =>
            nadam ? new NadamOfARelease(old) : new MomentumOfARelease(old);
        var source = Create(old: true);
        var parameters = CreateParameters();
        Step(source, parameters, CreateFirstGradients(parameters));
        byte[] checkpoint = source.Serialize();
        var restored = Create(old: false);
        var resumed = CloneParameters(parameters);

        restored.Deserialize(checkpoint);

        Assert.True(checkpoint.Length > restored.Serialize().Length);
        Step(source, parameters, CreateSecondGradients(parameters));
        Step(restored, resumed, CreateSecondGradients(resumed));
        AssertParametersEqual(nadam ? "Nadam" : "Momentum", parameters, resumed);
    }

    [Fact]
    public void Deserialize_CorruptExtensionTail_LeavesTheOptimizerStateUntouched()
    {
        // The restore is atomic: an unknown trailing section must throw BEFORE anything in the target optimizer changes,
        // including the step counter carried by the declared-state envelope.
        static AdamOptimizer<double, Tensor<double>, Tensor<double>> NewAdam() =>
            new(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01 });

        var source = NewAdam();
        var sourceParameters = CreateParameters();
        source.Step(new TapeStepContext<double>(sourceParameters, CreateFirstGradients(sourceParameters), 0.0));
        byte[] corrupt = source.Serialize();
        // Corrupt the LAST section's marker (the fused-plan section), so parsing fails only after the tape-state and
        // scheduler sections have been read: the point where the old restore had already changed live state.
        byte[] marker = System.Text.Encoding.UTF8.GetBytes("AiDotNet.FusedPlanOptimizerState.v1");
        int at = -1;
        for (int i = corrupt.Length - marker.Length; i >= 0 && at < 0; i--)
        {
            int j = 0;
            while (j < marker.Length && corrupt[i + j] == marker[j]) j++;
            if (j == marker.Length) at = i;
        }
        Assert.True(at >= 0, "the payload carries no fused-plan section to corrupt");
        corrupt[at + marker.Length - 1] = (byte)'X';

        // The target has its OWN trained state: three steps, so its moments and step count differ from the source's.
        var target = NewAdam();
        var targetParameters = CreateParameters();
        for (int i = 0; i < 3; i++)
            target.Step(new TapeStepContext<double>(targetParameters, CreateSecondGradients(targetParameters), 0.0));
        var momentsBefore = SnapshotTapeMoments(target);
        Assert.NotEmpty(momentsBefore);   // positive control: the target really holds moments that could be lost
        byte[] serializedBefore = target.Serialize();

        // A twin trained identically that never sees the corrupt payload: the reference for the next update.
        var twin = NewAdam();
        var twinParameters = CreateParameters();
        for (int i = 0; i < 3; i++)
            twin.Step(new TapeStepContext<double>(twinParameters, CreateSecondGradients(twinParameters), 0.0));
        Assert.Equal(serializedBefore, twin.Serialize());   // control: the twin really is identical before the restore

        Assert.Throws<InvalidOperationException>(() => target.Deserialize(corrupt));

        // Nothing changed: the whole optimizer serializes byte-identically (moments, step counter, options, scheduler),
        // the live moments keep their values, nothing was staged as pending, and the next update matches the twin's.
        Assert.Equal(serializedBefore, target.Serialize());
        var momentsAfter = SnapshotTapeMoments(target);
        Assert.Equal(momentsBefore.Count, momentsAfter.Count);
        foreach (var (field, values) in momentsBefore)
            Assert.Equal(values, momentsAfter[field]);
        Assert.Equal(0, PendingTapeTensorStateCount(target));

        target.Step(new TapeStepContext<double>(targetParameters, CreateSecondGradients(targetParameters), 0.0));
        twin.Step(new TapeStepContext<double>(twinParameters, CreateSecondGradients(twinParameters), 0.0));
        for (int p = 0; p < targetParameters.Length; p++)
            Assert.Equal(twinParameters[p].ToArray(), targetParameters[p].ToArray());
    }

    private static Dictionary<string, double[]> SnapshotTapeMoments(object optimizer)
    {
        var snapshot = new Dictionary<string, double[]>();
        for (var type = optimizer.GetType(); type is not null; type = type.BaseType)
        {
            foreach (var field in type.GetFields(System.Reflection.BindingFlags.NonPublic
                | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.DeclaredOnly))
            {
                if (field.GetValue(optimizer) is not System.Collections.Concurrent.ConcurrentDictionary<Tensor<double>, Tensor<double>> state)
                    continue;
                var values = state.Values.SelectMany(t => t.ToArray()).ToArray();
                if (values.Length > 0) snapshot[$"{type.Name}.{field.Name}"] = values;
            }
        }
        return snapshot;
    }

    private static int PendingTapeTensorStateCount(object optimizer)
    {
        for (var type = optimizer.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField("_pendingTapeTensorStates",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            if (field?.GetValue(optimizer) is System.Collections.ICollection pending) return pending.Count;
        }
        throw new InvalidOperationException("optimizer has no _pendingTapeTensorStates field");
    }
    [Fact]
    public void Adam8BitDeserialize_TruncatedTapeStatePayload_ThrowsInvalidOperationException()
    {
        var optimizer = CreateAdam8BitOptimizer();
        byte[] truncatedPayload = optimizer.Serialize();
        Array.Resize(ref truncatedPayload, truncatedPayload.Length - 1);
        var restored = CreateAdam8BitOptimizer();

        var exception = Assert.Throws<InvalidOperationException>(() => restored.Deserialize(truncatedPayload));

        Assert.Contains("truncated tape-state payload after the tape-step header", exception.Message);
    }

    [Fact]
    public void AdamWSerializeDeserialize_RestoresTheBatchAndEpochCounters()
    {
        // A checkpoint is the optimizer's full state. The batch counter (CurrentStep, advanced by OnBatchEnd) and the
        // epoch counter (CurrentEpoch, advanced by OnEpochEnd) were not in the payload, so a resumed optimizer reported
        // step 0 while its scheduler, moments and data cursor were at step 20.
        var source = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                WeightDecay = 0.0,
                LearningRateScheduler = new WarmupStableDecayScheduler(0.01, 5, 15, 10),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch
            }));
        for (int i = 0; i < 20; i++) source.OnBatchEnd();
        for (int i = 0; i < 3; i++) source.OnEpochEnd();
        Assert.Equal(20, source.CurrentStep);
        Assert.Equal(3, source.CurrentEpoch);

        var restored = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = 0.0 }));
        restored.Deserialize(source.Serialize());

        Assert.Equal(20, restored.CurrentStep);
        Assert.Equal(3, restored.CurrentEpoch);
        // The counters keep counting from the restored position.
        restored.OnBatchEnd();
        Assert.Equal(21, restored.CurrentStep);
    }

    [Fact]
    public void AdamWDeserialize_PayloadWithoutTheCounterSection_KeepsTheTargetCounters()
    {
        // A checkpoint written before the counter section existed ends after the fused-plan section. It must still load,
        // and it carries no counters, so the target's own counters are left as they were.
        var source = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null, Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = 0.0 }));
        for (int i = 0; i < 4; i++) source.OnBatchEnd();
        byte[] payload = source.Serialize();
        byte[] legacy = StripCounterSection(payload);

        var restored = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null, Common(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = 0.0 }));
        restored.OnBatchEnd();
        restored.Deserialize(legacy);
        Assert.Equal(1, restored.CurrentStep);
    }

    // The counter section is the payload's last record: marker string, step (int32), epoch (int32). Removing it gives
    // the byte layout a checkpoint had before the section was added. Any envelope after the optimizer body is kept.
    private static byte[] StripCounterSection(byte[] payload)
    {
        var marker = System.Text.Encoding.UTF8.GetBytes("AiDotNet.OptimizerCounters.v1");
        int at = -1;
        for (int i = payload.Length - marker.Length; i >= 0 && at < 0; i--)
        {
            bool match = true;
            for (int j = 0; j < marker.Length && match; j++) match = payload[i + j] == marker[j];
            if (match) at = i;
        }
        Assert.True(at > 0, "the serialized optimizer has no counter section");
        int start = at - 1;                        // the 7-bit length prefix of the marker string (one byte here)
        int end = at + marker.Length + 8;          // marker + step + epoch
        var result = new byte[payload.Length - (end - start)];
        Array.Copy(payload, 0, result, 0, start);
        Array.Copy(payload, end, result, start, payload.Length - end);
        return result;
    }

    private static TOptions Common<TOptions>(TOptions options)
        where TOptions : GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>
    {
        options.InitialLearningRate = 0.01;
        options.EnableGradientClipping = false;
        options.MaxIterations = 2;
        return options;
    }

    private static Adam8BitOptimizer<double, Tensor<double>, Tensor<double>> CreateAdam8BitOptimizer()
    {
        return new Adam8BitOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            Common(new Adam8BitOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                Min8BitSize = 0,
                BlockSize = 2,
                CompressBothMoments = true,
                QuantizationPercentile = 100.0,
                UseStochasticRounding = false,
                UseBFloat16MomentStorage = false
            }));
    }

    private static byte[] StripAdam8BitTapePayload(byte[] serialized)
    {
        using var stream = new MemoryStream(serialized);
        using var reader = new BinaryReader(stream);

        int baseDataLength = reader.ReadInt32();
        Assert.True(baseDataLength >= 0);
        Assert.True(stream.Position + baseDataLength <= serialized.Length);
        stream.Position += baseDataLength;

        _ = reader.ReadString();
        _ = reader.ReadInt32(); // magic
        int versionOffset = checked((int)stream.Position);
        _ = reader.ReadInt32();
        _ = reader.ReadInt32();
        _ = reader.ReadInt32();
        int numBlocks = reader.ReadInt32();

        bool compressBothMoments = reader.ReadBoolean();
        bool hasMState = reader.ReadBoolean();
        if (hasMState)
        {
            int mLength = reader.ReadInt32();
            stream.Position += compressBothMoments ? mLength : sizeof(double) * mLength;
            if (compressBothMoments)
            {
                stream.Position += sizeof(double) * numBlocks;
            }
        }

        bool hasVState = reader.ReadBoolean();
        if (hasVState)
        {
            int vLength = reader.ReadInt32();
            stream.Position += vLength + sizeof(double) * numBlocks;
        }

        int tapeOffset = checked((int)stream.Position);
        var legacyPayload = new byte[tapeOffset];
        Array.Copy(serialized, legacyPayload, tapeOffset);
        // Payloads that ended before the tape section were written by format version 2, which also had no
        // full-precision (below Min8BitSize) section; label it as such so it is a genuine legacy payload.
        BitConverter.GetBytes(2).CopyTo(legacyPayload, versionOffset);
        return legacyPayload;
    }

    private static Tensor<double>[] CreateParameters()
    {
        return new[]
        {
            Tensor(new[] { 2, 2 }, 0.25, -0.5, 0.75, -1.0),
            Tensor(new[] { 3 }, 1.25, -1.5, 0.5)
        };
    }

    private static Dictionary<Tensor<double>, Tensor<double>> CreateFirstGradients(Tensor<double>[] parameters)
    {
        return new Dictionary<Tensor<double>, Tensor<double>>
        {
            [parameters[0]] = Tensor(new[] { 2, 2 }, 0.10, -0.20, 0.05, 0.30),
            [parameters[1]] = Tensor(new[] { 3 }, -0.15, 0.25, -0.05)
        };
    }

    private static Dictionary<Tensor<double>, Tensor<double>> CreateSecondGradients(Tensor<double>[] parameters)
    {
        return new Dictionary<Tensor<double>, Tensor<double>>
        {
            [parameters[0]] = Tensor(new[] { 2, 2 }, -0.07, 0.11, -0.13, 0.17),
            [parameters[1]] = Tensor(new[] { 3 }, 0.19, -0.23, 0.29)
        };
    }

    private static void Step(
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> optimizer,
        Tensor<double>[] parameters,
        Dictionary<Tensor<double>, Tensor<double>> gradients)
    {
        optimizer.Step(new TapeStepContext<double>(parameters, gradients, 0.0));
    }

    private static Tensor<double>[] CloneParameters(Tensor<double>[] parameters)
    {
        return parameters.Select(CloneTensor).ToArray();
    }

    private static Tensor<double> CloneTensor(Tensor<double> source)
    {
        var clone = new Tensor<double>(source._shape);
        source.AsSpan().CopyTo(clone.AsWritableSpan());
        return clone;
    }

    private static Tensor<double> Tensor(int[] shape, params double[] values)
    {
        var tensor = new Tensor<double>(shape);
        Assert.Equal(tensor.Length, values.Length);
        values.CopyTo(tensor.AsWritableSpan());
        return tensor;
    }

    private static void AssertParametersEqual(string optimizerName, Tensor<double>[] expected, Tensor<double>[] actual)
    {
        for (int parameterIndex = 0; parameterIndex < expected.Length; parameterIndex++)
        {
            var expectedSpan = expected[parameterIndex].AsSpan();
            var actualSpan = actual[parameterIndex].AsSpan();
            Assert.Equal(expectedSpan.Length, actualSpan.Length);
            for (int elementIndex = 0; elementIndex < expectedSpan.Length; elementIndex++)
            {
                double difference = Math.Abs(expectedSpan[elementIndex] - actualSpan[elementIndex]);
                Assert.True(
                    difference <= 1e-9,
                    $"{optimizerName} parameter {parameterIndex} element {elementIndex} differed by {difference}. " +
                    $"Expected {expectedSpan[elementIndex]}, actual {actualSpan[elementIndex]}.");
            }
        }
    }
}
