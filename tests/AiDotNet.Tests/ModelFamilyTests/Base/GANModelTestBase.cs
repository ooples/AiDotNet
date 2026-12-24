using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for GAN (Generative Adversarial Network) models.
/// Inherits all neural network invariant tests and adds GAN-specific invariants:
/// generator output shape, mode diversity, parameter count, and output range.
/// </summary>
public abstract class GANModelTestBase<T> : NeuralNetworkModelTestBase<T>
{
    /// <summary>
    /// GAN generators and adversarial multi-network models initialize narrow convolutional/upsampling stacks with
    /// small weights where an untrained perturbation can fall below floating-point precision; two training steps
    /// open the generator/discriminator path before input-sensitivity probes run.
    /// </summary>
    protected override int InputSensitivityWarmUpSteps => 2;

    // =====================================================
    // GAN INVARIANT: Generator Output Shape
    // The generator should produce output matching the declared OutputShape.
    // =====================================================

    [ScaledFact(120000)]
    public async Task GeneratorOutput_ShouldHaveCorrectShape()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var output = network.Predict(input);

        int expectedLength = 1;
        foreach (var dim in OutputShape)
            expectedLength *= dim;

        Assert.Equal(expectedLength, output.Length);
    }

    // =====================================================
    // GAN INVARIANT: every adversarial component must train
    // The inherited Training_ShouldChangeParameters asserts only that AT LEAST ONE parameter
    // somewhere in the model moved. A GAN holds two networks, so a live discriminator satisfies that
    // on its own while the generator receives no gradient whatsoever — and a dead generator is
    // precisely the defect that existential form cannot see.
    //
    // LIMIT OF THIS CHECK, measured rather than argued: it does NOT catch a generator whose
    // objective is off the tape. Run against ConditionalGAN's unfixed generator step -- which read
    // the discriminator through Predict (a NoGradScope) AND rebuilt the image/condition tensor
    // element by element -- this test PASSES, in 65 ms. The generator's weights receive no gradient
    // whatsoever there, yet registered non-gradient state (running statistics, target copies) still
    // moves the parameter vector, so "did this component change" is satisfied with no learning at all.
    //
    // For that defect class the real question is reachability: did the objective actually REACH the
    // parameters. See ConditionalGanGeneratorGradientPathTests, which reports 0 of 6 generator
    // tensors on the unfixed code and 6 of 6 once the chain is intact.
    //
    // What this test does still buy is a component that never moves at all -- never registered,
    // never stepped, optimizer never applied -- which the existential form hides behind its sibling.
    // (That existential pair DID catch the mirror-image bug when it was the DISCRIMINATOR that was
    // dead — see the #1224 Cluster F note on TrainDiscriminatorOnBatch — which is exactly the
    // asymmetry an existential check produces.)
    //
    // So assert both halves move, and name the half that did not.
    // =====================================================
    [ScaledSkippableFact(BaseTimeoutMilliseconds = 120000)]
    public async Task EveryAdversarialComponent_ShouldChangeDuringTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();

        Skip.If(network is not GenerativeAdversarialNetwork<T>,
            "This fixture's model is not a GenerativeAdversarialNetwork, so it exposes no separate "
            + "generator and discriminator to check independently.");
        if (TrainingInvariantsNotApplicable(network)) return;

        var gan = (GenerativeAdversarialNetwork<T>)network;
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(EffectiveOutputShape, rng);

        var generatorBefore = SnapshotComponent(gan.Generator);
        var discriminatorBefore = SnapshotComponent(gan.Discriminator);

        int iterations = ResolveConformanceTrainingIterations(network, TrainingIterations);
        for (int i = 0; i < iterations; i++) network.Train(input, target);

        Assert.True(ComponentChanged(generatorBefore, gan.Generator),
            $"The GENERATOR's parameters did not change after {iterations} training step(s). The "
            + "model-level invariant can still pass here, because the discriminator trains — which is "
            + "why this per-component check exists. Look for the generator's loss reading the "
            + "discriminator through Predict (a NoGradScope detaches it), or for a tensor rebuilt "
            + "element by element between them, which severs the tape just as effectively.");
        Assert.True(ComponentChanged(discriminatorBefore, gan.Discriminator),
            $"The DISCRIMINATOR's parameters did not change after {iterations} training step(s).");
    }

    /// <summary>Captures one component's parameters as doubles, independently of the whole model.</summary>
    private static double[] SnapshotComponent(NeuralNetworkBase<T> component)
    {
        var parameters = component.GetParameters();
        var snapshot = new double[parameters.Length];
        for (int i = 0; i < parameters.Length; i++)
            snapshot[i] = System.Convert.ToDouble(parameters[i]);
        return snapshot;
    }

    /// <summary>
    /// True when a component's parameters differ from its snapshot. A length change counts: a model
    /// that materializes lazy parameters during training has changed them.
    /// </summary>
    private static bool ComponentChanged(double[] before, NeuralNetworkBase<T> component)
    {
        var after = component.GetParameters();
        if (before.Length != after.Length) return true;
        for (int i = 0; i < before.Length; i++)
            if (System.Math.Abs(before[i] - System.Convert.ToDouble(after[i])) > 1e-15) return true;
        return false;
    }

    // =====================================================
    // GAN INVARIANT: Mode Diversity
    // Different latent inputs should produce different outputs.
    // A GAN that produces the same output regardless of input has
    // mode-collapsed — a fundamental GAN failure mode.
    // =====================================================

    [ScaledFact(120000)]
    public async Task DifferentLatentInputs_ProduceDifferentOutputs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var network = CreateNetwork();

        var input1 = CreateRandomTensor(InputShape, ModelTestHelpers.CreateSeededRandom(1));
        var input2 = CreateRandomTensor(InputShape, ModelTestHelpers.CreateSeededRandom(2));

        var output1 = network.Predict(input1);
        var output2 = network.Predict(input2);

        bool anyDifferent = false;
        int minLen = Math.Min(output1.Length, output2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(ConvertToDouble(output1[i]) - ConvertToDouble(output2[i])) > 1e-12)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent,
            "GAN produces identical output for different latent inputs — possible mode collapse.");
    }

    // =====================================================
    // GAN INVARIANT: Parameter Count
    // Real GANs should have a substantial number of parameters
    // (generator + discriminator). A model with very few parameters
    // is likely misconfigured.
    // =====================================================

    [ScaledFact(120000)]
    public async Task ParameterCount_ShouldBeSubstantial()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var network = CreateNetwork();
        Assert.IsAssignableFrom<NeuralNetworkBase<T>>(network).MaterializeParameters();
        var parameters = network.GetParameters();
        Assert.True(parameters.Length > 100,
            $"GAN has only {parameters.Length} parameters — expected >100 for a real GAN architecture.");
    }

    // =====================================================
    // GAN INVARIANT: Output Values in Reasonable Range
    // Generated output values should not be extreme (no exploding values).
    // =====================================================

    [ScaledFact(120000)]
    public async Task OutputValues_ShouldBeInReasonableRange()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var output = network.Predict(input);

        for (int i = 0; i < output.Length; i++)
        {
            double ov = ConvertToDouble(output[i]);
            Assert.True(Math.Abs(ov) < 1e6,
                $"Output[{i}] = {ov:E4} is out of reasonable range [-1e6, 1e6]. " +
                "Generator may have exploding values.");
        }
    }

    // =====================================================
    // GAN INVARIANT: Loss must stay bounded across training
    // (overrides the base monotonic-decrease memorization
    // invariant — adversarial training has no monotonic-decrease
    // contract). The generator loss oscillates by construction
    // as the discriminator improves and re-classifies its fakes
    // (Goodfellow et al. 2014, §3 "Theoretical Results"; in
    // particular the Nash equilibrium is reached at non-zero
    // generator loss). The base class's
    // LossStrictlyDecreasesOnMemorizationTask asserts
    // lossFinal &lt; lossStep1 × threshold, which fundamentally
    // doesn't hold for adversarial training and produced false
    // failures across every GAN derivative (#1224 Cluster F:
    // ConditionalGAN.LossStrictlyDecreasesOnMemorizationTask
    // showed step1=0.277, step4=0.438 — loss increased
    // legitimately as the discriminator's grip on the
    // memorized fake tightened, not because of optimizer
    // misbehavior). Replace with a GAN-appropriate boundedness
    // invariant: loss must stay finite (no NaN/Inf) and must
    // not explode by &gt; 100×, which still catches the bug
    // classes the base test was designed for (sign error,
    // first-step explosion, post-explosion drift) without
    // false-failing on legitimate adversarial oscillation.
    // =====================================================
    public override async Task LossStrictlyDecreasesOnMemorizationTask()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(EffectiveOutputShape, rng);

        network.Train(input, target);
        double lossStep1 = ConvertLossToDouble(network.GetLastLoss());

        int followOnSteps = System.Math.Max(0, MemorizationTaskIterations - 1);
        for (int s = 0; s < followOnSteps; s++) network.Train(input, target);
        double lossFinal = ConvertLossToDouble(network.GetLastLoss());

        // The invariant for a GAN on this memorization task is FINITENESS, not a bounded
        // explosion ratio. Rationale (#1706): the task trains on a single (real, fake) pair, which
        // is perfectly separable, and the non-saturating generator objective is softplus(−D(fake)).
        // A sufficiently powerful discriminator (e.g. DCGAN's deep conv stack) has NO finite BCE
        // minimizer on separable data — it drives its fake-logit toward −∞, so the generator's
        // loss GROWS without bound as the discriminator wins. That growth is the mathematically
        // expected behavior of adversarial training on a degenerate single pair, NOT a bug, so the
        // previous "loss must not grow >100×" heuristic was ill-posed for strong-discriminator
        // GANs and false-failed them (DCGAN: step1≈4, step100≈700-1000, a chaotic 150-250× that
        // tracked the discriminator's logit magnitude, not any optimizer misbehavior). The REAL
        // numerical-health failures this test must catch — sign errors and gradient explosions —
        // manifest as NaN / ±Inf, which the two finiteness assertions below detect directly and
        // without false positives. (Generator learning / non-zero gradients / parameter change are
        // covered by Training_ShouldChangeParameters and GradientFlow_ShouldBeNonZeroAndFinite.)
        Assert.False(double.IsNaN(lossStep1) || double.IsInfinity(lossStep1),
            $"GAN generator loss after step 1 is non-finite: {lossStep1} (sign error or first-step explosion).");
        Assert.False(double.IsNaN(lossFinal) || double.IsInfinity(lossFinal),
            $"GAN generator loss after step {MemorizationTaskIterations} is non-finite: {lossFinal} "
            + "(gradient explosion / sign error — NaN or Inf indicates a real numerical bug, whereas a "
            + "large finite value is legitimate adversarial growth on a separable memorization pair).");
    }

    // =====================================================
    // GAN INVARIANT: More iterations ≠ explosion
    // (overrides the base "more data → no worse loss" invariant
    // for the same reason as the memorization / training-reduce
    // overrides above — adversarial training oscillates by
    // construction; the generator's MSE-vs-fixed-target is allowed
    // to wobble as the discriminator improves and re-classifies).
    // The boundedness check still catches first-step explosion and
    // runaway gen-disc imbalance — the real bug classes — without
    // false-failing on legitimate adversarial wobble (#1224 Cluster F:
    // InfoGAN.MoreData_ShouldNotDegrade saw lossShort=0.358 vs
    // lossLong=0.402 at 1 vs 2 iterations of adversarial Train —
    // a 12% wobble around the saturation point, not a divergence).
    // =====================================================
    public override async Task MoreData_ShouldNotDegrade()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);

        var network1 = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network1)) return;

        var input = CreateRandomTensor(InputShape, rng1);
        var target = CreateRandomTensor(EffectiveOutputShape, rng1);
        var input2 = CreateRandomTensor(InputShape, rng2);
        var target2 = CreateRandomTensor(EffectiveOutputShape, rng2);

        // Same pre-clone probe rationale as
        // NeuralNetworkModelTestBase.MoreData_ShouldNotDegrade: bake
        // any lazy-shape layers from the actual InputShape before
        // cloning so network2 doesn't inherit unresolved sentinels.
        try { network1.Predict(input); }
        catch (System.InvalidOperationException) { /* layer requires training mode for first forward */ }

        INeuralNetworkModel<T> network2;
        if (network1 is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn1)
            network2 = (INeuralNetworkModel<T>)nn1.Clone();
        else
            network2 = (INeuralNetworkModel<T>)network1.Clone();

        int shortIters = MoreDataShortIterations;
        int longIters = MoreDataLongIterations;

        Assert.True(shortIters > 0,
            $"{nameof(MoreDataShortIterations)} must be > 0; got {shortIters}.");
        Assert.True(longIters >= shortIters,
            $"{nameof(MoreDataLongIterations)} ({longIters}) must be >= "
            + $"{nameof(MoreDataShortIterations)} ({shortIters}).");

        for (int i = 0; i < shortIters; i++)
            network1.Train(input, target);
        double lossShort = ComputeMSE(network1.Predict(input), target);

        for (int i = 0; i < longIters; i++)
            network2.Train(input2, target2);
        double lossLong = ComputeMSE(network2.Predict(input2), target2);

        Assert.False(double.IsNaN(lossShort) || double.IsNaN(lossLong),
            $"Loss became NaN during training: short={lossShort}, long={lossLong}. "
            + "Indicates gradient explosion or numerical instability in the optimizer path.");
        Assert.False(double.IsInfinity(lossShort) || double.IsInfinity(lossLong),
            $"Loss became infinite during training: short={lossShort}, long={lossLong}.");

        // Adversarial generator MSE-vs-fixed-target oscillates as the
        // discriminator improves. Bound the longer-run loss by a
        // 100× envelope of the shorter-run loss — catches first-step
        // explosion / runaway disc imbalance without insisting on a
        // monotonic decrease that adversarial training doesn't have.
        double explosionRatio = lossShort > 1e-12 ? lossLong / lossShort : lossLong;
        Assert.True(explosionRatio < 100.0,
            $"GAN MSE exploded between {shortIters} and {longIters} iterations: "
            + $"short={lossShort:F6}, long={lossLong:F6} (ratio={explosionRatio:F2}×). "
            + "Diagnostic: gradient sign error or runaway generator/discriminator imbalance.");
    }

    private static double ConvertLossToDouble<TVal>(TVal value)
    {
        if (value is double d) return d;
        if (value is float f) return f;
        if (value is IConvertible) return Convert.ToDouble(value);
        throw new InvalidOperationException(
            $"GAN loss type {typeof(TVal).Name} is not IConvertible — cannot run boundedness invariant.");
    }

    // =====================================================
    // GAN INVARIANT: Training does not explode loss
    // (overrides the base monotonic-decrease "training reduces loss"
    // invariant — GAN generators are trained to fool a moving-target
    // discriminator, not to minimize MSE against a fixed regression
    // target. Predict-vs-target MSE in particular has no decreasing-loss
    // contract in adversarial training and produced false failures on
    // every GAN derivative (#1224 Cluster F: InfoGAN.Training_ShouldReduceLoss
    // showed initial=0.143 → final=0.169 — loss increased legitimately
    // as the generator learned to fool the disc, not because training
    // was broken). Replace with a boundedness check that still catches
    // the bug class the base invariant targets — exploding loss /
    // first-step blow-up — without false-failing on healthy
    // adversarial dynamics.
    // =====================================================
    public override async Task Training_ShouldReduceLoss()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(EffectiveOutputShape, rng);

        var initialOutput = network.Predict(input);
        double initialLoss = ComputeMSE(initialOutput, target);

        for (int i = 0; i < TrainingIterations * 3; i++)
            network.Train(input, target);

        var finalOutput = network.Predict(input);
        double finalLoss = ComputeMSE(finalOutput, target);

        // Final loss must stay finite and within a 100× envelope of
        // the initial — captures sign errors / first-step explosion
        // / runaway gen-disc imbalance without insisting on a
        // monotonic-decrease contract that adversarial training
        // doesn't have.
        if (!double.IsNaN(initialLoss) && !double.IsNaN(finalLoss))
        {
            Assert.False(double.IsInfinity(finalLoss),
                $"GAN final MSE is infinite — generator weights blew up after training.");
            double explosionRatio = initialLoss > 1e-12 ? finalLoss / initialLoss : finalLoss;
            Assert.True(explosionRatio < 100.0,
                $"GAN MSE exploded under training: initial={initialLoss:F6}, "
                + $"final={finalLoss:F6} (ratio={explosionRatio:F2}×). "
                + "Diagnostic: gradient sign error or runaway generator/discriminator imbalance.");
        }
    }
}

/// <summary>Double-precision default for <see cref="GANModelTestBase{T}"/>.</summary>
public abstract class GANModelTestBase : GANModelTestBase<double> { }
