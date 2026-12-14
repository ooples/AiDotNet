using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Fixtures;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class MultilayerPerceptronRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultilayerPerceptronRegression<double>();

    /// <summary>
    /// A perceptron's marginal effects vary from point to point, so at the probe location the
    /// ordering of two features can invert while the fit is good everywhere it was trained.
    /// Measured: x0 came out at 13.86 and x1 at 11.71, both correctly positive. The sign
    /// assertions still apply.
    /// </summary>
    protected override bool CoefficientOrderingInvariantApplicable => false;

    protected override string? Reference =>
        "sklearn.neural_network.MLPRegressor((10,), relu, adam lr=0.001, batch 32, 50 epochs, shuffle=False) on standardized X and y";

    /// <summary>One hidden layer of 10 ReLU units, Adam at 0.001, batches of 32, 50 epochs (the reference's schedule).</summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = new List<int> { featureCount, 10, 1 },
            MaxEpochs = 50,
            BatchSize = 32,
            LearningRate = 0.001,
            Seed = seed
        });
}

/// <summary>
/// Repeated fits in one process must neither retain memory nor slow down. Each training sample's loss gradient came
/// from a small gradient tape (LossFunctionExtensions.ComputeGradient); a top-level tape opened and disposed a tensor
/// arena of its own on every call, whose pooled buffers lived long enough to be promoted, so the old generation filled
/// with them and every young-generation collection got slower. Measured on 353 x 10 rows, 50 epochs, 20 fits: before
/// the fix a fit went from 0.5 s to 1.9 s with 38% of the time in GC; after it fits stay at 0.3-0.4 s. Memory left after
/// a full collection was flat before and after: the buffers were garbage, not a leak.
/// </summary>
/// <remarks>
/// Serial collection, and the fits run synchronously on the test thread. The checks compare this test's own fits with
/// each other (fastest late fit against fastest early fit; heap after a full collection, late readings against early
/// ones; each fitted model collectable), so what earlier tests left in the process (heap size, pools, tiered JIT) cannot
/// pass or fail them.
/// </remarks>
[Collection(ConvergenceSensitiveCollection.Name)]
public class MultilayerPerceptronRepeatedFitTests
{
    [Fact]
    public void RepeatedFits_RetainNoMemory_AndDoNotSlowDown()
    {
        var (x, y) = Data();

        // Both training paths: per sample (a loss with no per-element structure; the path whose per-sample tapes caused
        // the slowdown) and batched (the default MSE).
        foreach (bool perSample in new[] { true, false })
        {
            string path = perSample ? "per-sample training" : "batched training";
            MultilayerPerceptronRegression<double> NewModel(int seed) => new(
                new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
                {
                    LayerSizes = new List<int> { x.Columns, 10, 1 },
                    // Batched fits are about 8x faster; more epochs keep each timed fit near 0.2 s, long enough that a
                    // scheduler hiccup cannot make it look several times slower.
                    MaxEpochs = perSample ? 40 : 300,
                    BatchSize = 32,
                    LearningRate = 0.001,
                    Seed = seed,
                    LossFunction = perSample ? new PerSampleMeanSquaredErrorLoss() : new MeanSquaredErrorLoss<double>()
                });

            // Start from a collected heap, after warm-up fits (JIT, pools), so only this loop's own fits accumulate.
            for (int fit = 0; fit < 3; fit++)
            {
                NewModel(fit).Train(x, y);
            }

            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();

            // (a) No slowdown: the fastest of the last 5 fits within 2x the fastest of the first 5. No forced collection
            // inside the loop: it would sweep away the old-generation garbage whose build-up slowed the later fits.
            // Minima, because a stray pause (a background thread, the finalizer) slows single fits, not all of them;
            // the slowdown this guards against slowed every late fit (fastest late / fastest early was about 2.6).
            const int timedFits = 15;
            var times = new double[timedFits];
            var fitted = new List<WeakReference>(timedFits);
            for (int fit = 0; fit < timedFits; fit++)
            {
                (times[fit], var model) = TimedFit(NewModel, 10 + fit, x, y);
                fitted.Add(model);
            }

            double early = times.Take(5).Min(), late = times.Skip(timedFits - 5).Min();
            Assert.True(late <= 2.0 * early,
                $"{path}: late fits slowed down: fastest of the last 5 took {late:F0} ms, fastest of the first 5 {early:F0} ms " +
                $"(all: {string.Join(", ", times.Select(t => t.ToString("F0")))}).");

            // (b) Every fitted model is collectable as soon as it is dropped: nothing static or thread-static keeps a model
            // (or its weights, data, optimizer).
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            Assert.True(fitted.All(r => !r.IsAlive), $"{path}: dropped models still reachable (fit index): " +
                $"{string.Join(", ", Enumerable.Range(0, fitted.Count).Where(i => fitted[i].IsAlive))} of {fitted.Count}.");

            // (c) Nothing else accumulates either: the heap a full collection leaves behind, read after each of 9 fits;
            // the smallest of the last 3 readings may exceed the largest of the first 3 by under 2 MB (a leak of a few
            // hundred KB per fit, over the at least 4 fits between them, would not).
            var retained = new long[9];
            for (int fit = 0; fit < retained.Length; fit++)
            {
                NewModel(100 + fit).Train(x, y);
                retained[fit] = GC.GetTotalMemory(forceFullCollection: true);
            }

            long growth = retained.Skip(retained.Length - 3).Min() - retained.Take(3).Max();
            Assert.True(growth < 2L * 1024 * 1024,
                $"{path}: retained memory grew by {growth / 1024} KB " +
                $"(KB after each fit: {string.Join(", ", retained.Select(r => (r / 1024).ToString()))}).");
        }
    }

    // Builds the model itself and is not inlined, so no stack slot of the caller (an argument temporary included) still
    // holds the model when its collectability is checked.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static (double Milliseconds, WeakReference Model) TimedFit(
        Func<int, MultilayerPerceptronRegression<double>> newModel, int seed, Matrix<double> x, Vector<double> y)
    {
        var model = newModel(seed);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        model.Train(x, y);
        watch.Stop();
        return (watch.Elapsed.TotalMilliseconds, new WeakReference(model));
    }

    /// <summary>
    /// The batched loss gradient (one tape per minibatch) of every loss marked as a mean of per-element terms equals each
    /// sample's own gradient (one tape per sample), which is what the per-sample backward chains used before.
    /// </summary>
    [Fact]
    public void BatchedLossGradients_EqualPerSampleGradients_ForEveryElementwiseMeanLoss()
    {
        var losses = new ILossFunction<double>[]
        {
            new MeanSquaredErrorLoss<double>(), new MeanAbsoluteErrorLoss<double>(), new HuberLoss<double>(0.7),
            new LogCoshLoss<double>(), new CharbonnierLoss<double>(), new QuantileLoss<double>(0.3), new PoissonLoss<double>(),
            new MeanBiasErrorLoss<double>(), new HingeLoss<double>(), new SquaredHingeLoss<double>(), new ExponentialLoss<double>()
        };
        var rng = new Random(11);
        foreach (var loss in losses)
        {
            Assert.True(loss.GetType().IsDefined(typeof(ElementwiseMeanLossAttribute), inherit: false), loss.GetType().Name);
            foreach (int n in new[] { 1, 17, 32 })
            {
                var predicted = new Vector<double>(n);
                var actual = new Vector<double>(n);
                for (int i = 0; i < n; i++)
                {
                    // Positive predictions keep the Poisson log finite; signed targets exercise both hinge branches.
                    predicted[i] = 0.1 + rng.NextDouble() * 3.0;
                    actual[i] = rng.NextDouble() * 4.0 - 2.0;
                }

                var batched = loss.ComputePerSampleGradients(predicted, actual);
                for (int i = 0; i < n; i++)
                {
                    double alone = loss.ComputeGradient(predicted.GetSubVector(i, 1), actual.GetSubVector(i, 1))[0];
                    Assert.True(Math.Abs(batched[i] - alone) <= 1e-12 * Math.Max(1.0, Math.Abs(alone)),
                        $"{loss.GetType().Name}, n = {n}, sample {i}: batched {batched[i]:R}, per-sample {alone:R}.");
                }
            }
        }
    }

    /// <summary>
    /// A subclass is not assumed to keep its base's per-element structure, so it takes the per-sample path: an otherwise
    /// identical MSE trains through one tape per sample, as both models did before the batched path existed.
    /// </summary>
    private sealed class PerSampleMeanSquaredErrorLoss : MeanSquaredErrorLoss<double>
    {
    }

    /// <summary>
    /// Batched training (one matrix product per layer per minibatch, one loss-gradient tape per minibatch) gives the
    /// per-sample loop's fit and allocates far less. The per-sample loop is what a non-separable loss still takes; an MSE
    /// subclass forces it here. Measured on the diabetes training split (353 x 10, 50 epochs, batches of 32): parameters
    /// bit-identical; the multilayer perceptron 413 -> 100 MB per fit (two outputs: 414 -> 107 MB), neural network
    /// regression 394 -> 81 MB. Equality is asserted to 1e-12 relative rather than bitwise because the matrix products
    /// may add a sample's terms in a different order than the per-sample dot products on other hardware.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task BatchedTraining_GivesThePerSampleFit_WithFarLessAllocation()
    {
        await Task.Yield();
        var (x, y) = Data();
        foreach (var (mlp, outputs) in new[] { (true, 1), (true, 2), (false, 1) })
        {
            IFullModel<double, Matrix<double>, Vector<double>> Create(ILossFunction<double> loss) => mlp
                ? new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
                {
                    LayerSizes = new List<int> { x.Columns, 10, outputs }, MaxEpochs = 40, BatchSize = 32, LearningRate = 0.001,
                    Seed = 3, LossFunction = loss
                })
                : new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
                {
                    LayerSizes = new List<int> { x.Columns, 10, outputs }, Epochs = 40, BatchSize = 32, LearningRate = 0.001,
                    Seed = 3, LossFunction = loss
                });

            (Vector<double> Parameters, long Bytes) Fit(ILossFunction<double> loss)
            {
                var model = Create(loss);
#if NETCOREAPP3_0_OR_GREATER
                long before = GC.GetTotalAllocatedBytes(precise: true);
                model.Train(x, y);
                long allocated = GC.GetTotalAllocatedBytes(precise: true) - before;
#else
                // net471 has no precise process allocation counter; the parameter comparison still runs there.
                model.Train(x, y);
                long allocated = 0;
#endif
                // GetParameters() is the base class's B and Alphas, which these networks never train: compare the
                // network's own weights and biases instead.
                var parameters = NetworkParameters(model);
                Assert.Equal(outputs == 1 ? 71 : 82, parameters.Length);
                return (parameters, allocated);
            }

            Fit(new MeanSquaredErrorLoss<double>()); // JIT and one-time caches out of the measurement
            var batched = Fit(new MeanSquaredErrorLoss<double>());
            var perSample = Fit(new PerSampleMeanSquaredErrorLoss());
            string name = (mlp ? "MultilayerPerceptronRegression" : "NeuralNetworkRegression") + $" ({outputs} output(s))";

            Assert.Equal(perSample.Parameters.Length, batched.Parameters.Length);
            double maxRelative = 0;
            for (int i = 0; i < batched.Parameters.Length; i++)
            {
                double scale = Math.Max(1.0, Math.Abs(perSample.Parameters[i]));
                maxRelative = Math.Max(maxRelative, Math.Abs(batched.Parameters[i] - perSample.Parameters[i]) / scale);
            }

            Assert.True(maxRelative <= 1e-12,
                $"{name}: parameters differ by up to {maxRelative:G3} (relative) between batched and per-sample training.");
#if NETCOREAPP3_0_OR_GREATER
            Assert.True(batched.Bytes < 0.4 * perSample.Bytes,
                $"{name}: a fit allocated {batched.Bytes / 1048576.0:F0} MB batched vs {perSample.Bytes / 1048576.0:F0} MB " +
                "per sample; expected under 40% (measured about 25%).");
#endif
        }
    }

    /// <summary>
    /// Every trained weight and bias of a multilayer perceptron or neural network regression, layer by layer: weights
    /// row-major, then biases. (Their GetParameters() returns the inherited B and Alphas, which neither trains.)
    /// </summary>
    private static Vector<double> NetworkParameters(object model)
    {
        const System.Reflection.BindingFlags flags =
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        var type = model.GetType();
        var weights = (List<Matrix<double>>)type.GetField("_weights", flags)!.GetValue(model)!;
        var biases = (List<Vector<double>>)type.GetField("_biases", flags)!.GetValue(model)!;
        return Vector<double>.Concatenate(
            weights.Select(w => AiDotNet.Regression.RegressionEngineOps.FlattenRowMajor(w)).Concat(biases).ToList());
    }

    /// <summary>
    /// RReLU draws a new slope in every training forward pass and its derivative reads the last slope drawn, so a
    /// sample's backward pass is only correct when no other sample's forward pass ran since its own. This records
    /// every slope drawn for a negative input (forward) and every slope a derivative used (backward).
    /// </summary>
    private sealed class RecordingRReLU : AiDotNet.ActivationFunctions.RReLUActivation<double>
    {
        public List<(bool Forward, double Alpha)> Events { get; } = new();

        public override double Activate(double input)
        {
            double output = base.Activate(input);
            if (input < 0)
            {
                Events.Add((true, Alpha));
            }

            return output;
        }

        public override double Derivative(double input)
        {
            double derivative = base.Derivative(input);
            if (input < 0)
            {
                Events.Add((false, derivative));
            }

            return derivative;
        }
    }

    /// <summary>
    /// A stateful activation (RReLU), whether set as the vector or the scalar hidden activation, trains each sample with
    /// its own forward and backward pass back to back, so every derivative uses the slope drawn in that same sample's
    /// forward pass: each backward event directly follows the forward event that drew its slope. Neither model may
    /// batch it (the batch eligibility checks the scalar activation when there is no vector one), and the per-sample
    /// fallback may not forward the whole minibatch before back-propagating, both of which make every sample but the
    /// last differentiate with another sample's slope. A width-one hidden layer gives one slope per sample.
    /// </summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void StatefulActivation_EachSampleBackPropagatesWithItsOwnForwardState(bool mlp, bool vectorActivation)
    {
        const int rows = 64, features = 3;
        var rng = new Random(13);
        var x = new Matrix<double>(rows, features);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < features; j++)
            {
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
            }

            y[i] = x[i, 0] - 2.0 * x[i, 1] + 0.5 * x[i, 2];
        }

        var rrelu = new RecordingRReLU();
        IFullModel<double, Matrix<double>, Vector<double>> model = mlp
            ? new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { features, 1, 1 }, MaxEpochs = 3, BatchSize = 16, LearningRate = 0.01, Seed = 3,
                HiddenVectorActivation = vectorActivation ? rrelu : null,
                HiddenActivation = vectorActivation ? null : rrelu
            })
            : new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { features, 1, 1 }, Epochs = 3, BatchSize = 16, LearningRate = 0.01, Seed = 3,
                HiddenVectorActivation = vectorActivation ? rrelu : null,
                HiddenActivationFunction = vectorActivation ? null : rrelu
            });

        model.Train(x, y);

        var events = rrelu.Events;
        int backward = 0;
        for (int k = 0; k < events.Count; k++)
        {
            if (events[k].Forward)
            {
                continue;
            }

            backward++;
            Assert.True(k > 0 && events[k - 1].Forward && events[k - 1].Alpha.Equals(events[k].Alpha),
                $"Backward event {k} (slope {events[k].Alpha:R}) does not directly follow the forward pass that drew its " +
                $"slope; previous event: {(k > 0 ? (events[k - 1].Forward ? "forward " : "backward ") + events[k - 1].Alpha.ToString("R") : "none")}.");
        }

        Assert.True(backward >= 20, $"Only {backward} samples back-propagated through a negative RReLU input.");
    }

    /// <summary>
    /// What batching relies on for every activation marked batch-element-wise: activating or back-propagating two
    /// samples as one flat vector gives each sample's own result, and the scalar derivative is the diagonal of the vector
    /// Jacobian (which is what the per-sample path of neural network regression reads). Element-wise alone is not enough:
    /// RReLU (random slopes), Sign (Backward does not keep its input's shape) and Entmoid (Jacobian diagonal one ulp
    /// off the scalar derivative) fail these checks and are not marked, so models train them per sample.
    /// </summary>
    [Fact]
    public void ElementwiseActivations_ActTheSameOnAFlatBatchAsPerSample()
    {
        var types = typeof(AiDotNet.ActivationFunctions.ActivationFunctionBase<double>).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && t.IsGenericTypeDefinition && t.GetGenericArguments().Length == 1)
            .Select(t => { try { return t.MakeGenericType(typeof(double)); } catch (ArgumentException) { return null; } })
            .Where(t => t is not null && typeof(AiDotNet.ActivationFunctions.ActivationFunctionBase<double>).IsAssignableFrom(t))
            .ToList();
        var rng = new Random(5);
        var first = new Vector<double>(Enumerable.Range(0, 4).Select(_ => rng.NextDouble() * 6 - 3).ToArray());
        var second = new Vector<double>(Enumerable.Range(0, 4).Select(_ => rng.NextDouble() * 6 - 3).ToArray());
        var flat = Vector<double>.Concatenate(new[] { first, second });
        var upstream = new Vector<double>(Enumerable.Range(0, 8).Select(_ => rng.NextDouble() - 0.5).ToArray());
        int checkedCount = 0;
        var mismatches = new List<string>();
        foreach (var type in types)
        {
            var ctor = type!.GetConstructors().FirstOrDefault(c => c.GetParameters().All(p => p.HasDefaultValue));
            if (ctor is null)
            {
                continue;
            }

            var activation = (AiDotNet.ActivationFunctions.ActivationFunctionBase<double>)ctor.Invoke(
                ctor.GetParameters().Select(p => p.DefaultValue).ToArray());
            if (!activation.IsBatchElementwise)
            {
                continue;
            }

            checkedCount++;
            string name = type.Name;
            var batch = activation.Activate(flat);
            var perSample = Vector<double>.Concatenate(new[] { activation.Activate(first), activation.Activate(second) });
            AssertSame(perSample, batch, name + " Activate", mismatches);

            var batchBackward = activation.Backward(Tensor<double>.FromVector(flat), Tensor<double>.FromVector(upstream)).ToVector();
            var perSampleBackward = Vector<double>.Concatenate(new[]
            {
                activation.Backward(Tensor<double>.FromVector(first), Tensor<double>.FromVector(upstream.GetSubVector(0, 4))).ToVector(),
                activation.Backward(Tensor<double>.FromVector(second), Tensor<double>.FromVector(upstream.GetSubVector(4, 4))).ToVector()
            });
            AssertSame(perSampleBackward, batchBackward, name + " Backward", mismatches);

            var jacobianDiagonal = activation.Derivative(flat).Diagonal();
            AssertSame(jacobianDiagonal, flat.Transform(v => activation.Derivative(v)), name + " Derivative", mismatches);
        }

        Assert.True(mismatches.Count == 0, string.Join(Environment.NewLine, mismatches));
        Assert.True(checkedCount >= 28, $"Only {checkedCount} batch-element-wise activations were checked.");
    }

    private static void AssertSame(Vector<double> expected, Vector<double> actual, string what, List<string> mismatches)
    {
        if (expected.Length != actual.Length)
        {
            mismatches.Add($"{what}: length {actual.Length}, expected {expected.Length}.");
            return;
        }

        for (int i = 0; i < expected.Length; i++)
        {
            if (!expected[i].Equals(actual[i]))
            {
                mismatches.Add($"{what}: element {i} is {actual[i]:R}, expected {expected[i]:R}.");
                return;
            }
        }
    }

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        const int rows = 300, features = 5;
        var rng = new Random(7);
        var x = new Matrix<double>(rows, features);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            double sum = 0;
            for (int j = 0; j < features; j++)
            {
                x[i, j] = rng.NextDouble() * 10.0;
                sum += (j + 1) * x[i, j];
            }

            y[i] = sum + rng.NextDouble();
        }

        return (x, y);
    }

}
