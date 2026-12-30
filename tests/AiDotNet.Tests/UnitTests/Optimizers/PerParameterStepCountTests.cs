using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;
using OptimizerType = AiDotNet.Tensors.Engines.Compilation.OptimizerType;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The step count behind bias correction belongs to each parameter, as in torch.optim: a step without a gradient for a
/// parameter changes neither its weights, nor its state, nor its count.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class PerParameterStepCountTests
{
    private const int Steps = 7;

    // Expected values: torch 2.16.0 (float64), torch.optim.Adam(lr=0.01) and torch.optim.AdamW(lr=0.01, weight_decay=0.05)
    // over the parameters and gradients of TorchGradients; the second parameter's .grad is None on the absent steps.
    [Theory]
    [InlineData(false, true)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void MatchesTorch_WithAndWithoutMissingGradients(bool decoupledDecay, bool someStepsHaveNoGradient)
    {
        int[] absent = someStepsHaveNoGradient ? new[] { 1, 4, 5 } : Array.Empty<int>();
        double[] expectedFirst = decoupledDecay
            ? new[] { 0.43021201785313884, -0.9266101616656788, 1.9998518910408933 }
            : new[] { 0.4318572303586795, -0.9300000035000002, 2.006899737346276 };
        double[] expectedSecond = (decoupledDecay, someStepsHaveNoGradient) switch
        {
            (false, true) => new[] { 0.9945305317776928, -0.28889237461841993 },
            (true, true) => new[] { 0.9925515104469094, -0.28836314161713084 },
            (false, false) => new[] { 0.9828010011387099, -0.31814275697417504 },
            (true, false) => new[] { 0.9793746626801614, -0.31716690372550144 },
        };
        double[] expectedMoment = someStepsHaveNoGradient
            ? new[] { -0.059710000000000006, 0.032575999999999994 }
            : new[] { -0.07395628000000001, 0.04609344199999999 };
        double[] expectedVariance = someStepsHaveNoGradient
            ? new[] { 0.0002598800299900004, 3.917360839840004e-05 }
            : new[] { 0.0003495107690906502, 5.592167275521765e-05 };

        OnCpu(() =>
        {
            var optimizer = decoupledDecay
                ? (GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>)new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    { InitialLearningRate = 0.01, WeightDecay = 0.05, EnableGradientClipping = false })
                : new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    { InitialLearningRate = 0.01, EnableGradientClipping = false });
            var first = Values(0.5, -1.0, 2.0);
            var second = Values(1.0, -0.25);
            for (int t = 1; t <= Steps; t++)
            {
                var gradients = new Dictionary<Tensor<double>, Tensor<double>>
                {
                    [first] = Values(0.1 * t, -0.2, 0.05 * t * t - 0.4),
                };
                if (!absent.Contains(t)) gradients[second] = Values(0.3 - 0.1 * t, 0.02 * t);
                optimizer.Step(new TapeStepContext<double>(new[] { first, second }, gradients, 0.0));
            }

            AssertClose(expectedFirst, first.ToArray());
            AssertClose(expectedSecond, second.ToArray());
            var state = StateOf(optimizer, second, 1).Values.OrderBy(values => Math.Abs(values[0])).ToArray();
            AssertClose(expectedVariance, state[0]);
            AssertClose(expectedMoment, state[state.Length - 1]);
        });
    }

    [Fact]
    public void AdamW_FirstGradientAfterLayerDropUsesStepOneBiasCorrection() => OnCpu(() =>
    {
        var optimizer = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            { InitialLearningRate = 0.01, WeightDecay = 0.0, Epsilon = 1e-8, EnableGradientClipping = false });
        var active = Values(2.0);
        var skipped = Values(1.0);
        var parameters = new[] { active, skipped };
        optimizer.Step(new TapeStepContext<double>(parameters,
            new Dictionary<Tensor<double>, Tensor<double>> { [active] = Values(1.0) }, 0.0));
        Assert.Equal(1.0, skipped[0]);

        optimizer.Step(new TapeStepContext<double>(parameters,
            new Dictionary<Tensor<double>, Tensor<double>> { [active] = Values(1.0), [skipped] = Values(0.5) }, 0.0));
        // On its first update the corrected moments are g and g², even on the optimizer's second step.
        Assert.Equal(1.0 - 0.01 * 0.5 / (0.5 + 1e-8), skipped[0], 12);
    });

    public static IEnumerable<object[]> Optimizers()
        => new[] { "Adam", "AdamW", "Adam8Bit", "AMSGrad", "AdaMax", "Nadam", "RAdam", "Muon", "ASGD", "Adafactor" }
            .Select(name => new object[] { name });

    /// <summary>
    /// Every rule here is per parameter, so stepping three parameters together, some without a gradient on some steps,
    /// must equal three optimizers that each saw one parameter and only the steps that had its gradient.
    /// </summary>
    [Theory]
    [MemberData(nameof(Optimizers))]
    public void ParametersSteppedTogether_EqualEachSteppedAlone(string name) => OnCpu(() =>
    {
        var together = Parameters();
        var alone = Parameters();
        var joint = Create(name);
        var separate = alone.Select(_ => Create(name)).ToArray();
        for (int t = 1; t <= Steps; t++)
        {
            var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
            for (int p = 0; p < together.Length; p++)
            {
                if (IsAbsent(p, t)) continue;
                gradients[together[p]] = Gradient(together[p], p, t);
                separate[p].Step(new TapeStepContext<double>(
                    new[] { alone[p] },
                    new Dictionary<Tensor<double>, Tensor<double>> { [alone[p]] = Gradient(alone[p], p, t) },
                    0.0));
            }
            joint.Step(new TapeStepContext<double>(together, gradients, 0.0));
        }

        for (int p = 0; p < together.Length; p++)
        {
            Assert.Equal(alone[p].ToArray(), together[p].ToArray());
            var expected = StateOf(separate[p], alone[p], 0);
            var actual = StateOf(joint, together[p], p);
            Assert.Equal(expected.Keys, actual.Keys);
            foreach (var key in expected.Keys) Assert.Equal(expected[key], actual[key]);
        }
    });

    public static IEnumerable<object[]> StreamingOptimizers()
        => new[] { "Adam", "Adam8Bit", "AdamW8Bit", "AMSGrad8Bit", "AdaMax8Bit", "Nadam8Bit" }
            .SelectMany(name => new[] { new object[] { name, false }, new object[] { name, true } });

    [Theory]
    [MemberData(nameof(StreamingOptimizers))]
    public void StreamingOptimizers_CountEachParametersUpdates(string name, bool batched) => OnCpu(() =>
    {
        var together = Parameters();
        var alone = Parameters();
        var joint = CreateStreaming(name);
        var separate = alone.Select(_ => CreateStreaming(name)).ToArray();
        for (int t = 1; t <= Steps; t++)
        {
            var present = Enumerable.Range(0, together.Length).Where(p => !IsAbsent(p, t)).ToArray();
            joint.BeginStep();
            if (batched)
            {
                joint.ApplyBatch(
                    present.Select(p => together[p]).ToArray(), present.Select(p => Gradient(together[p], p, t)).ToArray());
            }
            else
            {
                foreach (int p in present) joint.Apply(together[p], Gradient(together[p], p, t));
            }
            joint.EndStep();

            foreach (int p in present)
            {
                separate[p].BeginStep();
                separate[p].Apply(alone[p], Gradient(alone[p], p, t));
                separate[p].EndStep();
            }
        }

        for (int p = 0; p < together.Length; p++) Assert.Equal(alone[p].ToArray(), together[p].ToArray());
    });

    /// <summary>
    /// Two ranks equal one process that steps the averaged gradients, when a parameter has no gradient on any rank (it
    /// is left alone) and when only one rank has one (the other counts as zero). The shard boundary cuts the second
    /// parameter. After step 3 the run is saved and carries on, in new coordinators and in one process.
    /// </summary>
    [Theory]
    [InlineData(DistributedStrategy.DDP, false)]
    [InlineData(DistributedStrategy.ZeRO1, false)]
    [InlineData(DistributedStrategy.ZeRO2, false)]
    [InlineData(DistributedStrategy.ZeRO2, true)]
    [InlineData(DistributedStrategy.FSDP, false)]
    [InlineData(DistributedStrategy.FSDP, true)]
    public void TwoRanks_EqualOneProcess(DistributedStrategy strategy, bool clips) => OnCpu(() =>
    {
        const int Ranks = 2, SavedAt = 3;
        var session = "step_counts_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, Ranks)
            .Select(rank => (ICommunicationBackend<double>)new InMemoryCommunicationBackend<double>(rank, Ranks, session)).ToArray();
        var ranks = new Tensor<double>[Ranks][];
        double[][]? savedParameters = null;
        byte[]? saved = null;
        try
        {
            Task.WhenAll(Enumerable.Range(0, Ranks).Select(rank => Task.Run(() =>
            {
                var parameters = ranks[rank] = Vectors();
                var optimizer = AdamW(clips);
                var coordinator = new DistributedTapeCoordinator<double>(backends[rank], strategy);
                for (int t = 1; t <= Steps; t++)
                {
                    var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
                    for (int p = 0; p < parameters.Length; p++)
                        if (RankHasGradient(rank, p, t)) gradients[parameters[p]] = Gradient(parameters[p], p, t + 100 * rank);
                    Assert.True(coordinator.SynchronizeUnscaleClipAndStep(
                        parameters, gradients, optimizer, null, null, null, null, 0.0, null));
                    if (t != SavedAt) continue;

                    byte[] payload = coordinator.ConsolidateOptimizerStateBytes(optimizer, parameters);
                    if (rank == 0)
                    {
                        saved = payload;
                        savedParameters = parameters.Select(p => p.ToArray()).ToArray();
                    }
                    coordinator.Dispose();
                    coordinator = new DistributedTapeCoordinator<double>(backends[rank], strategy);
                    optimizer = AdamW(clips);
                    coordinator.RestoreOptimizerStateFromConsolidatedBytes(optimizer, parameters, payload);
                }
                coordinator.Dispose();
            }))).GetAwaiter().GetResult();
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }

        var single = Vectors();
        StepOneProcess(AdamW(clips), single, 1, Steps, Ranks);
        for (int p = 0; p < single.Length; p++)
        {
            AssertClose(single[p].ToArray(), ranks[0][p].ToArray());
            Assert.Equal(ranks[0][p].ToArray(), ranks[1][p].ToArray());
        }

        Assert.NotNull(saved);
        Assert.NotNull(savedParameters);
        var resumed = savedParameters.Select(values => Values(values)).ToArray();
        var resumedOptimizer = AdamW(clips);
        resumedOptimizer.Deserialize(saved);
        StepOneProcess(resumedOptimizer, resumed, SavedAt + 1, Steps, Ranks);
        for (int p = 0; p < single.Length; p++) AssertClose(single[p].ToArray(), resumed[p].ToArray());
    });

    /// <summary>
    /// When every parameter gets a gradient on every step, the eager update has the bits of the rule before counts were
    /// kept per parameter: one step count, and so one pair of bias corrections, for all parameters.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllGradients_EagerUpdateKeepsTheBitsOfTheGlobalCountRule(bool decoupledDecay) => OnCpu(() =>
    {
        const double Rate = 0.01, Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-8;
        double decay = decoupledDecay ? 0.05 : 0.0;
        // Lengths with and without a remainder behind the vectorized part of the kernels.
        var shapes = new[] { new[] { 5, 7 }, new[] { 16 }, new[] { 3 } };

        var doubles = shapes.Select((shape, p) => Filled(p + 1, shape)).ToArray();
        var frozenDoubles = doubles.Select(p => (P: p.ToArray(), M: new double[p.Length], V: new double[p.Length])).ToArray();
        var doubleOptimizer = AdamFamily<double>(decoupledDecay, Rate, Beta1, Beta2, Epsilon, decay);
        var floats = doubles.Select(p => new Tensor<float>(p.ToArray().Select(value => (float)value).ToArray(), p.Shape.ToArray())).ToArray();
        var frozenFloats = floats.Select(p => (P: p.ToArray(), M: new float[p.Length], V: new float[p.Length])).ToArray();
        var floatOptimizer = AdamFamily<float>(decoupledDecay, Rate, Beta1, Beta2, Epsilon, decay);

        for (int t = 1; t <= Steps; t++)
        {
            double bc1 = 1.0 - Math.Pow(Beta1, t), bc2 = 1.0 - Math.Pow(Beta2, t);
            var doubleGradients = new Dictionary<Tensor<double>, Tensor<double>>();
            var floatGradients = new Dictionary<Tensor<float>, Tensor<float>>();
            for (int p = 0; p < shapes.Length; p++)
            {
                var gradient = Gradient(doubles[p], p, t);
                doubleGradients[doubles[p]] = gradient;
                double[] g = gradient.ToArray();
                float[] gf = g.Select(value => (float)value).ToArray();
                floatGradients[floats[p]] = new Tensor<float>(gf.ToArray(), shapes[p]);
                var (pd, md, vd) = frozenDoubles[p];
                var (pf, mf, vf) = frozenFloats[p];
                if (decoupledDecay)
                {
                    FusedOptimizer.AdamWStepHost(pd, 0, g, 0, md, 0, vd, 0, g.Length, Rate, Beta1, Beta2, Epsilon, decay, bc1, bc2);
                    double fbc1 = 1.0 - Math.Pow((float)Beta1, t), fbc2 = 1.0 - Math.Pow((float)Beta2, t);
                    FusedOptimizer.AdamWStepHost(pf, 0, gf, 0, mf, 0, vf, 0, gf.Length, (float)Rate, (float)Beta1, (float)Beta2,
                        (float)Epsilon, (float)decay, (float)fbc1, (float)fbc2);
                    continue;
                }

                for (int i = 0; i < g.Length; i++)
                {
                    md[i] = Beta1 * md[i] + (1.0 - Beta1) * g[i];
                    vd[i] = Beta2 * vd[i] + (1.0 - Beta2) * g[i] * g[i];
                    pd[i] -= Rate * (md[i] / bc1) / (Math.Sqrt(vd[i] / bc2) + Epsilon);

                    mf[i] = (float)((float)((float)Beta1 * mf[i]) + (float)((float)(1.0 - Beta1) * gf[i]));
                    vf[i] = (float)((float)((float)Beta2 * vf[i]) + (float)((float)((float)(1.0 - Beta2) * gf[i]) * gf[i]));
                    float corrected = mf[i] / (float)bc1, variance = vf[i] / (float)bc2;
                    float denominator = (float)Math.Sqrt(variance) + (float)Epsilon;
                    pf[i] -= (float)((float)((float)Rate * corrected) / denominator);
                }
            }

            doubleOptimizer.Step(new TapeStepContext<double>(doubles, doubleGradients, 0.0));
            floatOptimizer.Step(new TapeStepContext<float>(floats, floatGradients, 0.0f));
            for (int p = 0; p < shapes.Length; p++)
            {
                Assert.Equal(frozenDoubles[p].P, doubles[p].ToArray());
                Assert.Equal(frozenFloats[p].P, floats[p].ToArray());
            }
        }
    });

    /// <summary>
    /// The same for a compiled plan: its optimizer step has the bits of the kernel called with one global count. The
    /// loss is linear in the weights and the data are small multiples of 1/8, so the gradients carry no rounding.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllGradients_CompiledUpdateKeepsTheBitsOfTheGlobalCountRule(bool decoupledDecay) => OnCpu(() =>
    {
        // Plans take the coefficients in single precision.
        const float Rate = 0.01f, Beta1 = 0.9f, Beta2 = 0.999f, Epsilon = 1e-8f;
        float decay = decoupledDecay ? 0.05f : 0.0f;
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<double>.Invalidate();
            var layer = new DenseLayer<double>(3, (IActivationFunction<double>)new IdentityActivation<double>());
            var layers = new List<DenseLayer<double>> { layer };
            layer.Forward(Eighths(0, 4, 5));
            var parameters = layer.GetTrainableParameters().ToArray();
            var frozen = parameters.Select(p => p.ToArray()).ToArray();
            var m = parameters.Select(p => new double[p.Length]).ToArray();
            var v = parameters.Select(p => new double[p.Length]).ToArray();
            int[] lengths = parameters.Select(p => p.Length).ToArray();
            var owner = new object();
            for (int t = 1; t <= Steps; t++)
            {
                Tensor<double> input = Eighths(t, 4, 5), target = Eighths(100 + t, 4, 3);
                double[][] gradients;
                using (var tape = new GradientTape<double>())
                {
                    var byParameter = tape.ComputeGradients(LinearLoss(layer.Forward(input), target), parameters);
                    gradients = parameters.Select(p => byParameter[p].ToArray()).ToArray();
                }

                double bc1 = 1.0 - Math.Pow(Beta1, t), bc2 = 1.0 - Math.Pow(Beta2, t);
                if (decoupledDecay)
                    FusedOptimizer.AdamWUpdateSimdMulti(frozen, gradients, m, v, lengths, lengths.Length, Rate, Beta1, Beta2, Epsilon, decay, bc1, bc2);
                else
                    FusedOptimizer.AdamUpdateSimdMulti(frozen, gradients, m, v, lengths, lengths.Length, Rate, Beta1, Beta2, Epsilon, bc1, bc2);

                Assert.True(CompiledTapeTrainingStep<double>.TryStepWithFusedOptimizer(
                    layers, input, target, x => layer.Forward(x), LinearLoss, decoupledDecay ? OptimizerType.AdamW : OptimizerType.Adam,
                    learningRate: Rate, beta1: Beta1, beta2: Beta2, epsilon: Epsilon, weightDecay: decay, out double _, owner: owner));
                for (int p = 0; p < parameters.Length; p++) Assert.Equal(frozen[p], parameters[p].ToArray());
            }
        }
        finally
        {
            CompiledTapeTrainingStep<double>.Invalidate();
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    });

    private static Tensor<double> LinearLoss(Tensor<double> prediction, Tensor<double> target)
    {
        var engine = AiDotNetEngine.Current;
        return engine.ReduceSum(engine.TensorMultiply(prediction, target), null);
    }

    private static Tensor<double> Eighths(int seed, params int[] shape)
    {
        var random = new Random(seed);
        return new Tensor<double>(
            Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => random.Next(1, 17) / 8.0).ToArray(), shape);
    }

    private static GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> AdamFamily<T>(
        bool decoupledDecay, double rate, double beta1, double beta2, double epsilon, double decay)
    {
        if (decoupledDecay)
        {
            return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = rate, Beta1 = beta1, Beta2 = beta2, Epsilon = epsilon, WeightDecay = decay,
                EnableGradientClipping = false,
            });
        }

        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = rate, Beta1 = beta1, Beta2 = beta2, Epsilon = epsilon, EnableGradientClipping = false,
        });
    }

    /// <summary>
    /// LAMB follows timm: a parameter without a gradient is skipped, and the bias correction of every parameter uses
    /// the count of the whole group.
    /// </summary>
    [Fact]
    public void Lamb_SkipsAMissingGradientAndCountsStepsForTheGroup() => OnCpu(() =>
    {
        const double Rate = 0.01, Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-6, Decay = 0.05, MaxRatio = 10.0;
        var optimizer = new LAMBOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new LAMBOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = Rate, Beta1 = Beta1, Beta2 = Beta2, Epsilon = Epsilon, WeightDecay = Decay,
                ClipTrustRatio = true, MaxTrustRatio = MaxRatio, EnableGradientClipping = false,
            });
        var parameters = Parameters();
        var expected = parameters.Select(p => p.ToArray()).ToArray();
        var m = parameters.Select(p => new double[p.Length]).ToArray();
        var v = parameters.Select(p => new double[p.Length]).ToArray();
        for (int t = 1; t <= Steps; t++)
        {
            var gradients = PresentGradients(parameters, t);
            for (int p = 0; p < parameters.Length; p++)
            {
                if (IsAbsent(p, t)) continue;
                var g = gradients[parameters[p]].ToArray();
                double decay = parameters[p].Rank <= 1 ? 0.0 : Decay;
                var update = new double[g.Length];
                for (int i = 0; i < g.Length; i++)
                {
                    m[p][i] = Beta1 * m[p][i] + (1 - Beta1) * g[i];
                    v[p][i] = Beta2 * v[p][i] + (1 - Beta2) * g[i] * g[i];
                    update[i] = m[p][i] / (1 - Math.Pow(Beta1, t)) / (Math.Sqrt(v[p][i] / (1 - Math.Pow(Beta2, t))) + Epsilon)
                        + decay * expected[p][i];
                }

                double ratio = Math.Min(MaxRatio, Norm(expected[p]) / Norm(update));
                for (int i = 0; i < g.Length; i++) expected[p][i] -= Rate * ratio * update[i];
            }

            optimizer.Step(new TapeStepContext<double>(parameters, gradients, 0.0));
        }

        for (int p = 0; p < parameters.Length; p++) AssertClose(expected[p], parameters[p].ToArray());
    });

    [Fact]
    public void StreamingLamb_CountsStepsForTheGroup() => OnCpu(() =>
    {
        var together = Parameters();
        var alone = Parameters();
        var ownCount = Parameters();
        var joint = CreateStreaming("Lamb8Bit");
        var separate = alone.Select(_ => CreateStreaming("Lamb8Bit")).ToArray();
        var separateOwnCount = alone.Select(_ => CreateStreaming("Lamb8Bit")).ToArray();
        for (int t = 1; t <= Steps; t++)
        {
            joint.BeginStep();
            for (int p = 0; p < together.Length; p++)
            {
                separate[p].BeginStep();
                if (!IsAbsent(p, t))
                {
                    joint.Apply(together[p], Gradient(together[p], p, t));
                    separate[p].Apply(alone[p], Gradient(alone[p], p, t));
                    separateOwnCount[p].BeginStep();
                    separateOwnCount[p].Apply(ownCount[p], Gradient(ownCount[p], p, t));
                    separateOwnCount[p].EndStep();
                }
                separate[p].EndStep();
            }
            joint.EndStep();
        }

        for (int p = 0; p < together.Length; p++) Assert.Equal(alone[p].ToArray(), together[p].ToArray());
        Assert.NotEqual(ownCount[1].ToArray(), together[1].ToArray());
    });

    /// <summary>
    /// ScaledAdam follows its reference, which reads a missing gradient as zeros: the parameter's momentum moves it on.
    /// Also through the streaming step, which is handed only the gradients there are.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void ScaledAdam_TakesAMissingGradientAsZero(int accumulation) => OnCpu(() =>
    {
        var missing = Parameters();
        var streamed = Parameters();
        var zeros = Parameters();
        var withMissing = ScaledAdam(accumulation);
        var withStreaming = ScaledAdam(accumulation);
        var withZeros = ScaledAdam(accumulation);
        var adapter = Assert.IsAssignableFrom<IStagedClippingStreamingOptimizer<double>>(withStreaming.CreateStreamingStepAdapter());
        for (int t = 1; t <= 3 * Steps; t++)
        {
            withMissing.Step(new TapeStepContext<double>(missing, PresentGradients(missing, t), 0.0));
            withZeros.Step(new TapeStepContext<double>(
                zeros,
                zeros.Select((p, i) => (p, g: IsAbsent(i, t) ? new Tensor<double>(p.Shape.ToArray()) : Gradient(p, i, t)))
                    .ToDictionary(pair => pair.p, pair => pair.g),
                0.0));
            adapter.RegisterStepParameterOrder(streamed);
            adapter.BeginStep();
            for (int p = 0; p < streamed.Length; p++)
                if (!IsAbsent(p, t)) adapter.Apply(streamed[p], Gradient(streamed[p], p, t));
            adapter.EndStep();
        }

        for (int p = 0; p < zeros.Length; p++)
        {
            Assert.Equal(zeros[p].ToArray(), missing[p].ToArray());
            Assert.Equal(zeros[p].ToArray(), streamed[p].ToArray());
        }
    });

    /// <summary>A streaming step that is handed no gradient at all is a step on zeros for ScaledAdam.</summary>
    [Fact]
    public void ScaledAdam_StreamingStepWithoutAnyGradientStillSteps() => OnCpu(() =>
    {
        var streamed = Parameters();
        var direct = Parameters();
        var withStreaming = ScaledAdam(1);
        var withZeros = ScaledAdam(1);
        var adapter = Assert.IsAssignableFrom<IStagedClippingStreamingOptimizer<double>>(withStreaming.CreateStreamingStepAdapter());
        for (int t = 1; t <= 4; t++)
        {
            bool any = t % 2 == 1;
            var before = streamed[0].ToArray();
            adapter.RegisterStepParameterOrder(streamed);
            adapter.BeginStep();
            if (any)
                for (int p = 0; p < streamed.Length; p++) adapter.Apply(streamed[p], Gradient(streamed[p], p, t));
            adapter.EndStep();
            withZeros.Step(new TapeStepContext<double>(
                direct,
                direct.Select((p, i) => (p, g: any ? Gradient(p, i, t) : new Tensor<double>(p.Shape.ToArray())))
                    .ToDictionary(pair => pair.p, pair => pair.g),
                0.0));
            Assert.NotEqual(before, streamed[0].ToArray());
            for (int p = 0; p < direct.Length; p++) Assert.Equal(direct[p].ToArray(), streamed[p].ToArray());
        }
    });

    /// <summary>
    /// LAMB and LARS scale each parameter by norms of the whole parameter, so two ranks equal one process also when the
    /// shard boundary cuts a parameter: here the matrix, whose segments are flat although it takes weight decay.
    /// </summary>
    [Theory]
    [InlineData("LAMB", DistributedStrategy.ZeRO1)]
    [InlineData("LAMB", DistributedStrategy.ZeRO2)]
    [InlineData("LAMB", DistributedStrategy.FSDP)]
    [InlineData("LARS", DistributedStrategy.ZeRO1)]
    [InlineData("LARS", DistributedStrategy.ZeRO2)]
    [InlineData("LARS", DistributedStrategy.FSDP)]
    public void TwoRanks_ScaleASplitParameterByItsWholeNorms(string name, DistributedStrategy strategy) => OnCpu(() =>
    {
        const int Ranks = 2;
        static Tensor<double>[] Layout() => new[] { Filled(1, 5), Filled(2, 2, 3), Filled(3, 5) };
        var session = "whole_norms_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, Ranks)
            .Select(rank => (ICommunicationBackend<double>)new InMemoryCommunicationBackend<double>(rank, Ranks, session)).ToArray();
        var ranks = new Tensor<double>[Ranks][];
        try
        {
            Task.WhenAll(Enumerable.Range(0, Ranks).Select(rank => Task.Run(() =>
            {
                var parameters = ranks[rank] = Layout();
                var optimizer = Create(name);
                using var coordinator = new DistributedTapeCoordinator<double>(backends[rank], strategy);
                for (int t = 1; t <= Steps; t++)
                {
                    var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
                    for (int p = 0; p < parameters.Length; p++)
                        if (RankHasGradient(rank, p, t)) gradients[parameters[p]] = Gradient(parameters[p], p, t + 100 * rank);
                    Assert.True(coordinator.SynchronizeUnscaleClipAndStep(
                        parameters, gradients, optimizer, null, null, null, null, 0.0, null));
                }
            }))).GetAwaiter().GetResult();
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }

        var single = Layout();
        StepOneProcess(Create(name), single, 1, Steps, Ranks);
        for (int p = 0; p < single.Length; p++)
        {
            AssertClose(single[p].ToArray(), ranks[0][p].ToArray());
            Assert.Equal(ranks[0][p].ToArray(), ranks[1][p].ToArray());
        }
    });

    public static IEnumerable<object[]> WholeParameterCases()
        => new[] { "Muon", "Adafactor", "ScaledAdam", "DAdaptAdam" }.SelectMany(name =>
            new[] { DistributedStrategy.ZeRO1, DistributedStrategy.ZeRO2, DistributedStrategy.FSDP }
                .Select(strategy => new object[] { name, strategy }));

    /// <summary>
    /// Muon, Adafactor, ScaledAdam and D-Adaptation need whole parameters, so each rank steps the parameters it owns
    /// whole. Two ranks equal one process, also where a contiguous shard would cut the 3x4 matrix and where a parameter
    /// has no gradient on some steps. The run is saved after step 3 and goes on in new optimizers on two ranks; the
    /// saved state also resumes in one process, and on three ranks as in one process that averages three ranks.
    /// </summary>
    [Theory]
    [MemberData(nameof(WholeParameterCases))]
    public void Ranks_StepWholeParameters_AsOneProcess(string name, DistributedStrategy strategy) => OnCpu(() =>
    {
        const int Ranks = 2, SavedAt = 3;
        var (twoRanks, atSave, saved) = RunRanks(name, strategy, Ranks, WholeLayout(), 1, Steps, null, SavedAt);
        var single = WholeLayout();
        StepOneProcess(Create(name), single, 1, Steps, Ranks);
        for (int p = 0; p < single.Length; p++) AssertClose(single[p].ToArray(), twoRanks[p].ToArray());

        Assert.NotNull(saved);
        Assert.NotNull(atSave);
        var resumed = Copy(atSave);
        var resumedOptimizer = Create(name);
        resumedOptimizer.Deserialize(saved);
        StepOneProcess(resumedOptimizer, resumed, SavedAt + 1, Steps, Ranks);
        for (int p = 0; p < single.Length; p++) AssertClose(single[p].ToArray(), resumed[p].ToArray());

        var (threeRanks, _, _) = RunRanks(name, strategy, 3, Copy(atSave), SavedAt + 1, Steps, saved, saveAt: 0);
        var threeAsOne = Copy(atSave);
        var threeAsOneOptimizer = Create(name);
        threeAsOneOptimizer.Deserialize(saved);
        StepOneProcess(threeAsOneOptimizer, threeAsOne, SavedAt + 1, Steps, 3);
        for (int p = 0; p < single.Length; p++) AssertClose(threeAsOne[p].ToArray(), threeRanks[p].ToArray());
    });

    private static Tensor<double>[] WholeLayout() => new[] { Filled(1, 5), Filled(2, 3, 4), Filled(3, 2, 3), Filled(4, 5) };

    private static Tensor<double>[] Copy(Tensor<double>[] parameters)
        => parameters.Select(p => new Tensor<double>(p.ToArray(), p.Shape.ToArray())).ToArray();

    // Runs steps from..to on the ranks, after restoring a payload if one is given. At step saveAt the run is saved and
    // goes on in new coordinators and optimizers restored from it. Returns rank 0's parameters (every rank must hold
    // the same), and the parameters and payload at saveAt.
    private static (Tensor<double>[] Parameters, Tensor<double>[]? AtSave, byte[]? Saved) RunRanks(
        string name, DistributedStrategy strategy, int ranks, Tensor<double>[] start, int from, int to, byte[]? restore, int saveAt)
    {
        var session = "whole_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, ranks)
            .Select(rank => (ICommunicationBackend<double>)new InMemoryCommunicationBackend<double>(rank, ranks, session)).ToArray();
        var results = new Tensor<double>[ranks][];
        Tensor<double>[]? atSave = null;
        byte[]? saved = null;
        try
        {
            Task.WhenAll(Enumerable.Range(0, ranks).Select(rank => Task.Run(() =>
            {
                var parameters = results[rank] = Copy(start);
                var optimizer = Create(name);
                var coordinator = new DistributedTapeCoordinator<double>(backends[rank], strategy);
                if (restore is not null) coordinator.RestoreOptimizerStateFromConsolidatedBytes(optimizer, parameters, restore);
                for (int t = from; t <= to; t++)
                {
                    var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
                    for (int p = 0; p < parameters.Length; p++)
                        if (RankHasGradient(rank, p, t)) gradients[parameters[p]] = Gradient(parameters[p], p, t + 100 * rank);
                    Assert.True(coordinator.SynchronizeUnscaleClipAndStep(
                        parameters, gradients, optimizer, null, null, null, null, 0.0, null));
                    if (t != saveAt) continue;

                    byte[] payload = coordinator.ConsolidateOptimizerStateBytes(optimizer, parameters);
                    if (rank == 0)
                    {
                        saved = payload;
                        atSave = Copy(parameters);
                    }
                    coordinator.Dispose();
                    coordinator = new DistributedTapeCoordinator<double>(backends[rank], strategy);
                    optimizer = Create(name);
                    coordinator.RestoreOptimizerStateFromConsolidatedBytes(optimizer, parameters, payload);
                }
                coordinator.Dispose();
            }))).GetAwaiter().GetResult();
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }

        for (int rank = 1; rank < ranks; rank++)
            for (int p = 0; p < start.Length; p++) Assert.Equal(results[0][p].ToArray(), results[rank][p].ToArray());
        return (results[0], atSave, saved);
    }

    /// <summary>Training, saving, loading into a new optimizer and training on equals training without the break.</summary>
    [Theory]
    [InlineData("Adafactor")]
    [InlineData("AdafactorWithMomentum")]
    [InlineData("ScheduleFree")]
    [InlineData("ScaledAdam")]
    [InlineData("ScaledAdamAccumulating")]
    [InlineData("DAdaptAdam")]
    [InlineData("LAMB")]
    public void SavedState_ContinuesAsUninterruptedTraining(string name) => OnCpu(() =>
    {
        // The save lands inside an accumulation period of 3, and parameter 1 has no gradient on the step before or after.
        const int SavedAt = 4, Total = 12;
        var uninterrupted = Parameters();
        var broken = Parameters();
        var optimizer = Create(name);
        var first = Create(name);
        for (int t = 1; t <= Total; t++)
            optimizer.Step(new TapeStepContext<double>(uninterrupted, PresentGradients(uninterrupted, t), 0.0));
        for (int t = 1; t <= SavedAt; t++)
            first.Step(new TapeStepContext<double>(broken, PresentGradients(broken, t), 0.0));

        byte[] saved = first.Serialize();
        var resumed = Create(name);
        resumed.Deserialize(saved);
        var restored = broken.Select(p => new Tensor<double>(p.ToArray(), p.Shape.ToArray())).ToArray();
        for (int t = SavedAt + 1; t <= Total; t++)
            resumed.Step(new TapeStepContext<double>(restored, PresentGradients(restored, t), 0.0));

        for (int p = 0; p < restored.Length; p++) Assert.Equal(uninterrupted[p].ToArray(), restored[p].ToArray());
    });

    /// <summary>
    /// An optimizer that already trained loads a checkpoint that lacks part of the state - the declared state, or all
    /// tape state - and must not mix in what it held: it steps like a new optimizer that loaded the same checkpoint.
    /// </summary>
    [Theory]
    [InlineData("Adam", false)]
    [InlineData("AdamW", false)]
    [InlineData("AMSGrad", false)]
    [InlineData("LAMB", false)]
    [InlineData("LARS", false)]
    [InlineData("ASGD", false)]
    [InlineData("Adam", true)]
    [InlineData("AMSGrad", true)]
    [InlineData("AdaMax", true)]
    [InlineData("Nadam", true)]
    [InlineData("RAdam", true)]
    [InlineData("LAMB", true)]
    [InlineData("LARS", true)]
    [InlineData("Muon", true)]
    [InlineData("ASGD", true)]
    [InlineData("Adafactor", true)]
    [InlineData("ScheduleFree", true)]
    [InlineData("ScaledAdam", true)]
    [InlineData("DAdaptAdam", true)]
    public void OldCheckpoint_LoadedAfterTraining_KeepsNothingOfThatTraining(string name, bool withoutTapeState) => OnCpu(() =>
    {
        var saving = Create(name);
        var saved = Parameters();
        for (int t = 1; t <= 4; t++) saving.Step(new TapeStepContext<double>(saved, PresentGradients(saved, t), 0.0));
        byte[] old = WithoutDeclaredState(saving.Serialize());
        if (withoutTapeState) old = WithoutTapeState(old);

        var used = Create(name);
        var earlier = Copy(saved);
        for (int t = 5; t <= 11; t++) used.Step(new TapeStepContext<double>(earlier, PresentGradients(earlier, t), 0.0));
        used.Deserialize(old);
        var fresh = Create(name);
        fresh.Deserialize(old);

        // The same tensors the earlier training stepped, so state it left behind would be found again.
        for (int p = 0; p < saved.Length; p++) saved[p].AsSpan().CopyTo(earlier[p].AsWritableSpan());
        var expected = Copy(saved);
        for (int t = 5; t <= 9; t++)
        {
            used.Step(new TapeStepContext<double>(earlier, PresentGradients(earlier, t), 0.0));
            fresh.Step(new TapeStepContext<double>(expected, PresentGradients(expected, t), 0.0));
        }

        for (int p = 0; p < expected.Length; p++) Assert.Equal(expected[p].ToArray(), earlier[p].ToArray());
    });

    // The payload without the declared-state block and its trailer (block length, then the 0xA1D057A7 marker), if any.
    private static byte[] WithoutDeclaredState(byte[] payload)
    {
        if (BitConverter.ToInt32(payload, payload.Length - sizeof(int)) != unchecked((int)0xA1D057A7)) return payload;
        int block = BitConverter.ToInt32(payload, payload.Length - (2 * sizeof(int)));
        int inner = payload.Length - (2 * sizeof(int)) - block;
        Assert.InRange(inner, 1, payload.Length - 1);
        return payload.Take(inner).ToArray();
    }

    // The payload up to the section of the tape state, which starts with its length-prefixed name.
    private static byte[] WithoutTapeState(byte[] payload)
    {
        byte[] marker = System.Text.Encoding.UTF8.GetBytes("AiDotNet.GradientTapeOptimizerState.");
        int at = Enumerable.Range(1, payload.Length - marker.Length)
            .First(i => marker.Select((value, j) => payload[i + j] == value).All(same => same));
        return payload.Take(at - 1).ToArray();
    }

    /// <summary>After Reset the moments start at zero, so the step count of their bias correction must too.</summary>
    [Theory]
    [InlineData("Adam")]
    [InlineData("LAMB")]
    [InlineData("LARS")]
    [InlineData("Adafactor")]
    [InlineData("ScaledAdam")]
    [InlineData("DAdaptAdam")]
    public void Reset_StartsAFreshRun(string name) => OnCpu(() =>
    {
        var used = Create(name);
        var warmUp = Parameters();
        for (int t = 1; t <= Steps; t++) used.Step(new TapeStepContext<double>(warmUp, PresentGradients(warmUp, t), 0.0));
        used.Reset();

        var expected = Parameters();
        var actual = Parameters();
        var fresh = Create(name);
        for (int t = 1; t <= Steps; t++)
        {
            fresh.Step(new TapeStepContext<double>(expected, PresentGradients(expected, t), 0.0));
            used.Step(new TapeStepContext<double>(actual, PresentGradients(actual, t), 0.0));
        }

        for (int p = 0; p < expected.Length; p++) Assert.Equal(expected[p].ToArray(), actual[p].ToArray());
    });

    /// <summary>
    /// The sharded optimizers that step one flat vector cannot leave out a parameter for one step, so they refuse it;
    /// a parameter that never has a gradient keeps its value.
    /// </summary>
    [Fact]
    public void FlatVectorStep_RefusesAGradientThatIsMissingOnSomeStepsOnly() => OnCpu(() =>
    {
        var backend = new InMemoryCommunicationBackend<double>(0, 1, "presence_" + Guid.NewGuid().ToString("N"));
        backend.Initialize();
        try
        {
            var optimizer = new PresenceProbe(AdamW(clips: false), new ShardingConfiguration<double>(backend));
            Assert.Null(optimizer.Agree(new object()));
            var frozenMiddle = new Gradients((2, true), (3, false), (1, true));
            Assert.Equal(new[] { true, false, true }, (optimizer.Agree(frozenMiddle) ?? throw new InvalidOperationException()).Select(run => run.HasGradient));
            Assert.NotNull(optimizer.Agree(frozenMiddle));
            var error = Assert.Throws<InvalidOperationException>(() => optimizer.Agree(new Gradients((2, false), (3, false), (1, true))));
            Assert.Contains("1 of 3 changed", error.Message);
            optimizer.Reset();
            Assert.NotNull(optimizer.Agree(new Gradients((2, false), (3, false), (1, true))));

            // The part of the vector from element 1 on, as a shard holds it.
            var updated = new Vector<double>(new[] { 10.0, 20.0, 30.0, 40.0, 50.0 });
            PresenceProbe.Keep(frozenMiddle.LastGradientRuns, new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0 }), updated, 1);
            Assert.Equal(new[] { 10.0, 2.0, 3.0, 4.0, 50.0 }, updated.ToArray());
        }
        finally
        {
            backend.Shutdown();
        }
    });

    private sealed class Gradients : IGradientPresenceSource
    {
        public Gradients(params (int Length, bool HasGradient)[] runs) => LastGradientRuns = runs;

        public IReadOnlyList<(int Length, bool HasGradient)>? LastGradientRuns { get; }
    }

    private sealed class PresenceProbe : DDPOptimizer<double, Tensor<double>, Tensor<double>>
    {
        public PresenceProbe(IOptimizer<double, Tensor<double>, Tensor<double>> wrapped, IShardingConfiguration<double> configuration)
            : base(wrapped, configuration)
        {
        }

        public IReadOnlyList<(int Length, bool HasGradient)>? Agree(object model) => AgreeOnGradientPresence(model);

        public static void Keep(
            IReadOnlyList<(int Length, bool HasGradient)>? runs, Vector<double> original, Vector<double> updated, int start)
            => KeepParametersWithoutGradient(runs, original, updated, start);
    }

    private static Dictionary<Tensor<double>, Tensor<double>> PresentGradients(Tensor<double>[] parameters, int step)
    {
        var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
        for (int p = 0; p < parameters.Length; p++)
            if (!IsAbsent(p, step)) gradients[parameters[p]] = Gradient(parameters[p], p, step);
        return gradients;
    }

    private static double Norm(double[] values) => Math.Sqrt(values.Sum(value => value * value));

    private static ScaledAdamOptimizer<double, Tensor<double>, Tensor<double>> ScaledAdam(int accumulation) => new(null,
        new ScaledAdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            GradientAccumulationPeriod = accumulation, ClippingScale = 2.0, ClippingUpdatePeriod = 2, SizeUpdatePeriod = 2,
        });

    // The one process sees the ranks' average; a rank without a gradient adds nothing to it.
    private static void StepOneProcess(
        GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer, Tensor<double>[] parameters, int from, int to, int ranks)
    {
        for (int t = from; t <= to; t++)
        {
            var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
            for (int p = 0; p < parameters.Length; p++)
            {
                var sum = new double[parameters[p].Length];
                bool any = false;
                for (int rank = 0; rank < ranks; rank++)
                {
                    if (!RankHasGradient(rank, p, t)) continue;
                    any = true;
                    var local = Gradient(parameters[p], p, t + 100 * rank).ToArray();
                    for (int i = 0; i < sum.Length; i++) sum[i] += local[i] / ranks;
                }
                if (any) gradients[parameters[p]] = new Tensor<double>(sum, parameters[p].Shape.ToArray());
            }
            optimizer.Step(new TapeStepContext<double>(parameters, gradients, 0.0));
        }
    }

    // Parameter 1 has no gradient anywhere on steps 2 and 5; parameter 2 has one only on rank 1 on step 4.
    private static bool RankHasGradient(int rank, int parameter, int step)
        => parameter switch { 1 => step is not (2 or 5), 2 => step != 4 || rank == 1, _ => true };

    private static bool IsAbsent(int parameter, int step)
        => parameter switch { 1 => step is 1 or 4 or 5, 2 => step is 2 or 7, _ => false };

    private static Tensor<double>[] Parameters() => new[] { Filled(1, 3, 4), Filled(2, 2, 3), Filled(3, 5) };

    private static Tensor<double>[] Vectors() => new[] { Filled(1, 5), Filled(2, 4), Filled(3, 5) };

    private static Tensor<double> Gradient(Tensor<double> parameter, int index, int step)
        => Filled(1000 + 17 * index + 131 * step, parameter.Shape.ToArray());

    private static Tensor<double> Filled(int seed, params int[] shape)
    {
        var random = new Random(seed);
        var values = Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => random.NextDouble() - 0.5).ToArray();
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> Values(params double[] values) => new(values, new[] { values.Length });

    private static AdamWOptimizer<double, Tensor<double>, Tensor<double>> AdamW(bool clips) => new(null,
        new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
        { InitialLearningRate = 0.01, WeightDecay = 0.05, EnableGradientClipping = clips, MaxGradientNorm = 0.4 });

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Create(string name)
    {
        GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer = name switch
        {
            "Adam" => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "AdamW" => new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "Adam8Bit" => new Adam8BitOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "AMSGrad" => new AMSGradOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "AdaMax" => new AdaMaxOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "Nadam" => new NadamOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "RAdam" => new RAdamOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "LAMB" => new LAMBOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "LARS" => new LARSOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "Muon" => new MuonOptimizer<double, Tensor<double>, Tensor<double>>(),
            "ASGD" => new ASGDOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "Adafactor" => new AdafactorOptimizer<double, Tensor<double>, Tensor<double>>(),
            "AdafactorWithMomentum" => new AdafactorOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdafactorOptimizerOptions<double, Tensor<double>, Tensor<double>> { Beta1 = 0.9 }),
            "ScheduleFree" => new ScheduleFreeAdamWOptimizer<double, Tensor<double>, Tensor<double>>(),
            "DAdaptAdam" => new DAdaptAdamOptimizer<double, Tensor<double>, Tensor<double>>(),
            "ScaledAdam" => ScaledAdam(accumulation: 1),
            "ScaledAdamAccumulating" => ScaledAdam(accumulation: 3),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
        };
        // A global-norm clip couples the parameters, which is not what this test is about.
        ((GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>)optimizer.GetOptions()).EnableGradientClipping = false;
        return optimizer;
    }

    private static IStreamingOptimizer<double> CreateStreaming(string name) => name switch
    {
        "Adam" => new FullPrecisionStreamingAdam<double>(0.01, weightDecay: 0.05),
        "Adam8Bit" => new StreamingAdam8Bit<double>(0.01),
        "AdamW8Bit" => new StreamingAdamW8Bit<double>(0.01, 0.9, 0.999, 1e-8, 0.05),
        "AMSGrad8Bit" => new StreamingAMSGrad8Bit<double>(0.01, 0.9, 0.999, 1e-8, 0.05),
        "AdaMax8Bit" => new StreamingAdaMax8Bit<double>(0.01, 0.9, 0.999, 1e-8),
        "Nadam8Bit" => new StreamingNadam8Bit<double>(0.01, 0.9, 0.999, 1e-8),
        "Lamb8Bit" => new StreamingLamb8Bit<double>(0.01, 0.9, 0.999, 1e-6, 0.05, true, 10.0, true),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    /// <summary>The parameter's saved state tensors by name.</summary>
    private static SortedDictionary<string, double[]> StateOf(
        GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer, Tensor<double> parameter, int index)
    {
        var state = new SortedDictionary<string, double[]>(StringComparer.Ordinal);
        foreach (string key in optimizer.GetSortedTapeStateKeyNames())
        {
            var tensor = optimizer.TryExtractShardTapeStateTensor(key, parameter, index, parameter.Length, out _);
            if (tensor is not null) state[key] = tensor.ToArray();
        }
        return state;
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    private static void OnCpu(Action body)
    {
        var saved = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try { body(); }
        finally { AiDotNetEngine.Current = saved; }
    }
}
