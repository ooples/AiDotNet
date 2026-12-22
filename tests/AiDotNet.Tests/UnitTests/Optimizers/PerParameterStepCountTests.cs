using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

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

    public static IEnumerable<object[]> Optimizers()
        => new[] { "Adam", "AdamW", "Adam8Bit", "AMSGrad", "AdaMax", "Nadam", "RAdam", "LAMB", "Muon", "ASGD", "Adafactor", "ScaledAdam" }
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
        => new[] { "Adam", "Adam8Bit", "AdamW8Bit", "AMSGrad8Bit", "AdaMax8Bit", "Nadam8Bit", "Lamb8Bit" }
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

    // The one process sees the ranks' average; a rank without a gradient adds nothing to it.
    private static void StepOneProcess(
        AdamWOptimizer<double, Tensor<double>, Tensor<double>> optimizer, Tensor<double>[] parameters, int from, int to, int ranks)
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
                if (any) gradients[parameters[p]] = Values(sum);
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
            "Muon" => new MuonOptimizer<double, Tensor<double>, Tensor<double>>(),
            "ASGD" => new ASGDOptimizer<double, Tensor<double>, Tensor<double>>(null),
            "Adafactor" => new AdafactorOptimizer<double, Tensor<double>, Tensor<double>>(),
            "ScaledAdam" => new ScaledAdamOptimizer<double, Tensor<double>, Tensor<double>>(),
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
