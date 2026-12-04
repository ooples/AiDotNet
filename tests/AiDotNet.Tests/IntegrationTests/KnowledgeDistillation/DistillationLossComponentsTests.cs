using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TrainingMonitoring;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// Distillation loss components (soft KL, hard CE, teacher entropy, top-1 agreement): the bridge against an
/// independent double-precision reference, and the build's KD loop reporting them per epoch and per monitor interval.
/// </summary>
public sealed class DistillationLossComponentsTests
{
    // float.IsFinite does not exist on .NET Framework 4.7.1.
    private static bool IsFiniteSingle(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

    private const int C = DistillationComponentSlots.Count;

    private static double[] ReferenceFull(double[] s, double[] t, int[]? idx, int rows, int cols, double temp, double alpha)
    {
        bool labeled = alpha > 0 && idx is not null;
        var sums = new double[C];
        for (int r = 0; r < rows; r++)
        {
            int o = r * cols;
            double maxS = double.NegativeInfinity, maxT = double.NegativeInfinity;
            for (int c = 0; c < cols; c++) { maxS = Math.Max(maxS, s[o + c]); maxT = Math.Max(maxT, t[o + c]); }
            double zS = 0, zT = 0, z1 = 0;
            for (int c = 0; c < cols; c++)
            {
                zS += Math.Exp((s[o + c] - maxS) / temp);
                zT += Math.Exp((t[o + c] - maxT) / temp);
                z1 += Math.Exp(s[o + c] - maxS);
            }
            double kl = 0, ent = 0, agree = 0;
            for (int c = 0; c < cols; c++)
            {
                double u = (t[o + c] - maxT) / temp - Math.Log(zT);
                double v = (s[o + c] - maxS) / temp - Math.Log(zS);
                double p = Math.Exp(u);
                kl += p * (u - v);
                ent -= p * u;
                if (s[o + c] == maxS && t[o + c] == maxT) agree = 1;
            }
            sums[DistillationComponentSlots.SoftKlTemperatureScaled] += temp * temp * kl;
            sums[DistillationComponentSlots.TeacherEntropy] += ent;
            sums[DistillationComponentSlots.Top1Agreement] += agree;
            sums[DistillationComponentSlots.Rows] += 1;
            // An ignored row (label < 0) carries no hard-label term, so it is not a labeled row.
            if (labeled && idx is not null && idx[r] >= 0)
            {
                sums[DistillationComponentSlots.LabeledRows] += 1;
                sums[DistillationComponentSlots.HardCrossEntropy] += -(s[o + idx[r]] - maxS - Math.Log(z1));
            }
        }
        return sums;
    }

    private static double[] ReferenceSparse(double[] s, double[] q, int[] topIdx, int[]? idx, int rows, int cols, int k,
        double temp, double alpha)
    {
        bool labeled = alpha > 0 && idx is not null;
        var sums = new double[C];
        for (int r = 0; r < rows; r++)
        {
            int o = r * cols;
            double maxS = double.NegativeInfinity;
            for (int c = 0; c < cols; c++) maxS = Math.Max(maxS, s[o + c]);
            double zS = 0, z1 = 0;
            for (int c = 0; c < cols; c++) { zS += Math.Exp((s[o + c] - maxS) / temp); z1 += Math.Exp(s[o + c] - maxS); }
            double kl = 0, ent = 0, mass = 0, studentTop = 0, bestQ = 0;
            int best = -1;
            for (int j = 0; j < k; j++)
            {
                int c = topIdx[r * k + j];
                double qj = q[r * k + j];
                double v = (s[o + c] - maxS) / temp - Math.Log(zS);
                mass += qj;
                studentTop += Math.Exp(v);
                if (qj > 0) { kl += qj * (Math.Log(qj) - v); ent -= qj * Math.Log(qj); }
                if (best < 0 || qj > bestQ) { best = c; bestQ = qj; }
            }
            if (k < cols)
            {
                double tail = Math.Max(0, 1 - mass);
                if (tail > 0) { kl += tail * (Math.Log(tail) - Math.Log(1 - studentTop)); ent -= tail * Math.Log(tail); }
            }
            sums[DistillationComponentSlots.SoftKlTemperatureScaled] += temp * temp * kl;
            sums[DistillationComponentSlots.TeacherEntropy] += ent;
            sums[DistillationComponentSlots.Top1Agreement] += s[o + best] == maxS ? 1 : 0;
            sums[DistillationComponentSlots.Rows] += 1;
            // An ignored row (label < 0) carries no hard-label term, so it is not a labeled row.
            if (labeled && idx is not null && idx[r] >= 0)
            {
                sums[DistillationComponentSlots.LabeledRows] += 1;
                sums[DistillationComponentSlots.HardCrossEntropy] += -(s[o + idx[r]] - maxS - Math.Log(z1));
            }
        }
        return sums;
    }

    private static float[] Random(int seed, int n)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 6 - 3)).ToArray();
    }

    private static void AssertSums(double[] expected, Tensor<float> acc, string what)
    {
        var actual = acc.ToArray();
        for (int i = 0; i < C; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-4 * Math.Max(1.0, Math.Abs(expected[i])),
                $"{what}: slot {i} expected {expected[i]} got {actual[i]}");
    }

    [Theory]
    [InlineData(0.0, false)]
    [InlineData(0.4, true)]
    [InlineData(1.0, true)]
    public void Bridge_FullAndSparseComponents_MatchReference(double alpha, bool withLabels)
    {
        const int rows = 6, cols = 41, k = 7;
        const double temp = 2.0;
        IEngine engine = AiDotNetEngine.Current;
        var s = Random(5, rows * cols);
        var t = Random(9, rows * cols);
        s[cols / 2] = 9f; // row 0 agrees
        t[cols / 2] = 9f;
        int[]? idx = withLabels ? Enumerable.Range(0, rows).Select(r => r == 2 ? -1 : (r * 13 + 1) % cols).ToArray() : null;
        var sT = new Tensor<float>(s, new[] { rows, cols });
        var tT = new Tensor<float>(t, new[] { rows, cols });
        var idxT = idx is null ? null : new Tensor<int>(idx, new[] { rows });

        var acc = new Tensor<float>(new[] { C });
        var loss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            engine, sT, tT, null, idxT, temp, alpha, acc).ToArray()[0];
        var expected = ReferenceFull(s.Select(v => (double)v).ToArray(), t.Select(v => (double)v).ToArray(), idx, rows, cols, temp, alpha);
        AssertSums(expected, acc, "full");
        double blended = withLabels && alpha > 0
            ? ((1 - alpha) * expected[0] + alpha * expected[1]) / rows
            : expected[0] / rows;
        Assert.True(Math.Abs(blended - loss) <= 2e-4 * Math.Max(1, Math.Abs(blended)), $"loss {loss} vs components {blended}");

        // A second call adds on top.
        DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(engine, sT, tT, null, idxT, temp, alpha, acc);
        AssertSums(expected.Select(v => 2 * v).ToArray(), acc, "full x2");

        var (topP, topI) = DistillationTensorEngineBridge<float>.TemperatureSoftmaxTopK(engine, tT, temp, k);
        var accS = new Tensor<float>(new[] { C });
        DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLoss(
            engine, sT, topP, topI, null, idxT, temp, alpha, precomputedFlatTopIndices: null, componentAccumulator: accS);
        var expectedS = ReferenceSparse(s.Select(v => (double)v).ToArray(), topP.ToArray().Select(v => (double)v).ToArray(),
            topI.ToArray(), idx, rows, cols, k, temp, alpha);
        AssertSums(expectedS, accS, "sparse");
    }

    // Gradchecks for a trainable teacher: the gradient each loss hands its teacher-side input must match central
    // differences of the same loss, per entry and (for top-K probabilities, which live on a simplex) along directions
    // that move mass between two entries of a row.
    private const int GcRows = 4, GcCols = 23, GcK = 5;
    private const double GcTemp = 2.0;

    private static Tensor<TN> TensorOf<TN>(double[] values, int[] shape)
    {
        var ops = MathHelper.GetNumericOperations<TN>();
        return new Tensor<TN>(values.Select(v => ops.FromDouble(v)).ToArray(), shape);
    }

    private static double[] ValuesOf<TN>(Tensor<TN> t)
    {
        var ops = MathHelper.GetNumericOperations<TN>();
        return t.ToArray().Select(v => ops.ToDouble(v)).ToArray();
    }

    private static (double[] Q, Tensor<int> Indices) TeacherTopK()
    {
        var (p, idx) = DistillationTensorEngineBridge<double>.TemperatureSoftmaxTopKFallback(
            AiDotNetEngine.Current,
            new Tensor<double>(Random(11, GcRows * GcCols).Select(v => (double)v).ToArray(), new[] { GcRows, GcCols }),
            GcTemp,
            GcK);
        return (p.ToArray(), idx);
    }

    private static double[] StudentLogits() => Random(3, GcRows * GcCols).Select(v => (double)v).ToArray();

    private static double[] AnalyticGradient<TN>(Func<Tensor<TN>, Tensor<TN>> loss, double[] at, int[] shape)
    {
        var x = TensorOf<TN>(at, shape);
        IReadOnlyDictionary<Tensor<TN>, Tensor<TN>> grads;
        using (var tape = new GradientTape<TN>())
        {
            var l = loss(x);
            grads = tape.ComputeGradients(l, new[] { x });
        }
        Assert.True(grads.TryGetValue(x, out var g), "no gradient reached the trainable teacher input");
        return ValuesOf(g);
    }

    private static double LossAt<TN>(Func<Tensor<TN>, Tensor<TN>> loss, double[] at, int[] shape)
        => ValuesOf(loss(TensorOf<TN>(at, shape)))[0];

    private static void Gradcheck<TN>(
        Func<Tensor<TN>, Tensor<TN>> loss, double[] at, int[] shape, double h, double tol, int simplexRow, string what)
    {
        var analytic = AnalyticGradient(loss, at, shape);
        Assert.Equal(at.Length, analytic.Length);
        double magnitude = 0;
        for (int i = 0; i < at.Length; i++)
        {
            var plus = (double[])at.Clone();
            var minus = (double[])at.Clone();
            plus[i] += h;
            minus[i] -= h;
            double numeric = (LossAt(loss, plus, shape) - LossAt(loss, minus, shape)) / (2 * h);
            magnitude += Math.Abs(numeric);
            Assert.True(Math.Abs(numeric - analytic[i]) <= tol * Math.Max(1.0, Math.Abs(numeric)),
                $"{what}: d/dx[{i}] analytic {analytic[i]} vs central difference {numeric}");
        }
        Assert.True(magnitude > 1e-6, $"{what}: the gradient check ran on a vanishing gradient");

        if (simplexRow <= 0) return;
        // Sum-preserving directions: x_i + e, x_j - e within one row.
        for (int r = 0; r < at.Length / simplexRow; r++)
        {
            for (int j = 1; j < simplexRow; j++)
            {
                int a = r * simplexRow, b = r * simplexRow + j;
                var plus = (double[])at.Clone();
                var minus = (double[])at.Clone();
                plus[a] += h; plus[b] -= h;
                minus[a] -= h; minus[b] += h;
                double numeric = (LossAt(loss, plus, shape) - LossAt(loss, minus, shape)) / (2 * h);
                double directional = analytic[a] - analytic[b];
                Assert.True(Math.Abs(numeric - directional) <= tol * Math.Max(1.0, Math.Abs(numeric)),
                    $"{what}: sum-preserving direction ({a}, {b}) analytic {directional} vs central difference {numeric}");
            }
        }
    }

    private static Func<Tensor<TN>, Tensor<TN>> SparseFallbackLoss<TN>(Tensor<int> indices)
    {
        var student = TensorOf<TN>(StudentLogits(), new[] { GcRows, GcCols });
        return q => DistillationTensorEngineBridge<TN>.SparseTopKTailDistillationLossFallback(
            AiDotNetEngine.Current, student, q, indices, null, null, null, GcRows, GcCols, GcK, GcTemp, 0.0, false);
    }

    [Fact]
    public void Bridge_SparseTopKTail_DifferentiatesTrainableTeacherProbabilities()
    {
        // A trainable teacher's top-K probabilities sit on the tape as a [rows, 1, K] source, so the bridge's reshape to
        // [rows, K] is recorded and the loss must hand dLoss/dq back through it.
        var (q, indices) = TeacherTopK();
        var shape = new[] { GcRows, 1, GcK };
        Func<Tensor<double>, Tensor<double>> loss64 = x => DistillationTensorEngineBridge<double>.SparseTopKTailDistillationLoss(
            AiDotNetEngine.Current, TensorOf<double>(StudentLogits(), new[] { GcRows, GcCols }), x, indices, null, null, GcTemp, 0.0);
        Gradcheck(loss64, q, shape, 1e-6, 1e-6, GcK, "bridge sparse loss (float64)");
        Func<Tensor<float>, Tensor<float>> loss32 = x => DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLoss(
            AiDotNetEngine.Current, TensorOf<float>(StudentLogits(), new[] { GcRows, GcCols }), x, indices, null, null, GcTemp, 0.0);
        Gradcheck(loss32, q, shape, 1e-3, 3e-2, GcK, "bridge sparse loss (float32)");
    }

    [Fact]
    public void Bridge_SparseTopKTailFallback_DifferentiatesTrainableTeacherProbabilities()
    {
        // The composed fallback directly, so it stays covered once an engine supplies the fused op.
        var (q, indices) = TeacherTopK();
        var shape = new[] { GcRows, GcK };
        Gradcheck(SparseFallbackLoss<double>(indices), q, shape, 1e-6, 1e-6, GcK, "sparse fallback (float64)");
        Gradcheck(SparseFallbackLoss<float>(indices), q, shape, 1e-3, 3e-2, GcK, "sparse fallback (float32)");
    }

    [Fact]
    public void Bridge_SparseTopKTailFallback_WidenedTypeKeepsTheTeacherGradient()
    {
        // A type the fallback widens to float (Half) must still hand the teacher probabilities their gradient.
        var (q, indices) = TeacherTopK();
        var shape = new[] { GcRows, GcK };
        var reference = AnalyticGradient(SparseFallbackLoss<float>(indices), q, shape);
        var widened = AnalyticGradient(SparseFallbackLoss<Half>(indices), q, shape);
        for (int i = 0; i < q.Length; i++)
            Assert.True(Math.Abs(widened[i] - reference[i]) <= 2e-2 * Math.Max(1.0, Math.Abs(reference[i])),
                $"Half dq[{i}] {widened[i]} vs float {reference[i]}");
    }

    private static Func<Tensor<TN>, Tensor<TN>> DenseFallbackLoss<TN>()
    {
        var student = TensorOf<TN>(StudentLogits(), new[] { GcRows, GcCols });
        return t => DistillationTensorEngineBridge<TN>.DistillationKlCrossEntropyFallback(
            AiDotNetEngine.Current, student, t, null, null, GcRows, GcCols, GcTemp, 0.0, false);
    }

    private static double[] TeacherLogits() => Random(11, GcRows * GcCols).Select(v => (double)v).ToArray();

    [Fact]
    public void Bridge_DenseKlFallback_DifferentiatesTrainableTeacherLogits()
    {
        var t = TeacherLogits();
        var shape = new[] { GcRows, GcCols };
        Gradcheck(DenseFallbackLoss<double>(), t, shape, 1e-6, 1e-6, 0, "dense KL fallback (float64)");
        Gradcheck(DenseFallbackLoss<float>(), t, shape, 1e-3, 3e-2, 0, "dense KL fallback (float32)");
    }

    [Fact]
    public void Bridge_DenseKlFallback_WidenedTypeKeepsTheTeacherGradient()
    {
        var t = TeacherLogits();
        var shape = new[] { GcRows, GcCols };
        var reference = AnalyticGradient(DenseFallbackLoss<float>(), t, shape);
        var widened = AnalyticGradient(DenseFallbackLoss<Half>(), t, shape);
        for (int i = 0; i < t.Length; i++)
            Assert.True(Math.Abs(widened[i] - reference[i]) <= 2e-2 * Math.Max(1.0, Math.Abs(reference[i])),
                $"Half dz_t[{i}] {widened[i]} vs float {reference[i]}");
    }

    private static Func<Tensor<TN>, Tensor<TN>> TopKFallbackObjective<TN>()
    {
        // A fixed linear read-out of the top-K probabilities, so the check covers every kept probability.
        var weights = TensorOf<TN>(Random(29, GcRows * GcK).Select(v => (double)v).ToArray(), new[] { GcRows, GcK });
        return z =>
        {
            var engine = AiDotNetEngine.Current;
            var (p, _) = DistillationTensorEngineBridge<TN>.TemperatureSoftmaxTopKFallback(engine, z, GcTemp, GcK);
            return engine.ReduceSum(engine.TensorMultiply(p, weights), new[] { 0, 1 }, keepDims: false);
        };
    }

    [Fact]
    public void Bridge_TemperatureSoftmaxTopKFallback_DifferentiatesTrainableTeacherLogits()
    {
        var z = TeacherLogits();
        var shape = new[] { GcRows, GcCols };
        Gradcheck(TopKFallbackObjective<double>(), z, shape, 1e-6, 1e-6, 0, "top-K fallback (float64)");
        Gradcheck(TopKFallbackObjective<float>(), z, shape, 1e-3, 3e-2, 0, "top-K fallback (float32)");
        var reference = AnalyticGradient(TopKFallbackObjective<float>(), z, shape);
        var widened = AnalyticGradient(TopKFallbackObjective<Half>(), z, shape);
        for (int i = 0; i < z.Length; i++)
            Assert.True(Math.Abs(widened[i] - reference[i]) <= 2e-2 * Math.Max(1.0, Math.Abs(reference[i])),
                $"Half top-K dz[{i}] {widened[i]} vs float {reference[i]}");
    }

    [Fact]
    public void Bridge_BindsTheFusedComponentOverloadsWhenTheEngineDeclaresThem()
    {
        // An engine that declares the component overloads must have them bound; a silent bind failure would fall back to
        // the slower composed path with every reference test still passing.
        bool declared = typeof(IEngine).GetMethods().Any(m =>
            m.Name == "TensorSparseTopKTailDistillationLoss" && m.GetParameters().Length == 8)
            && typeof(IEngine).GetMethods().Any(m =>
                m.Name == "TensorDistillationKlCrossEntropy" && m.GetParameters().Length == 7);
        Assert.Equal(declared, DistillationTensorEngineBridge<float>.HasFusedLossComponents);
        Assert.Equal(declared, DistillationTensorEngineBridge<double>.HasFusedLossComponents);
    }

    [Fact]
    public void Bridge_RejectsAccumulatorOfWrongShape()
    {
        var s = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 2, 2 });
        Assert.Throws<ArgumentException>(() => DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            AiDotNetEngine.Current, s, s, null, null, 1.0, 0.0, new Tensor<float>(new[] { C - 1 })));
    }

    private static NeuralNetwork<float> Classifier(int inputDim, int numClasses, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: inputDim,
            outputSize: numClasses,
            layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(16, activationFunction: new TanhActivation<float>()),
                new DenseLayer<float>(numClasses, activationFunction: new IdentityActivation<float>()),
            });
        var net = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, inputDim }));
        var p = net.GetParameters();
        for (int i = 0; i < p.Length; i++) p[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.12);
        net.UpdateParameters(p);
        return net;
    }

    private static (Tensor<float> X, Tensor<float> Y) Data(int rows, int inputDim, int numClasses)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(41);
        var x = new Tensor<float>(new[] { rows, inputDim });
        var y = new Tensor<float>(new[] { rows, numClasses });
        for (int r = 0; r < rows; r++)
        {
            int cls = r % numClasses;
            y[r, cls] = 1f;
            for (int c = 0; c < inputDim; c++)
                x[r, c] = (c % numClasses == cls ? 1.25f : -0.15f) + (float)((rng.NextDouble() - 0.5) * 0.1);
        }
        return (x, y);
    }

    private sealed class RecordingMonitor : TrainingMonitor<float>
    {
        public string SessionId { get; private set; } = string.Empty;
        public int EndSessionCalls { get; private set; }

        public override string StartSession(string sessionName, Dictionary<string, object>? metadata = null)
        {
            SessionId = base.StartSession(sessionName, metadata);
            return SessionId;
        }

        public override void EndSession(string sessionId)
        {
            EndSessionCalls++;
            base.EndSession(sessionId);
        }
    }

    private static (AiModelBuilder<float, Tensor<float>, Tensor<float>> Builder, List<float> EpochLosses)
        KdBuilder(int epochs, int numClasses, int sparseTopK)
    {
        const int inputDim = 12;
        var teacher = Classifier(inputDim, numClasses, 11);
        var student = Classifier(inputDim, numClasses, 29);
        var epochLosses = new List<float>();
        var optimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = epochs });
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherForward = teacher.Predict,
            SparseTopK = sparseTopK,
            SparseTopKMinimumClasses = 16,
            Temperature = 2.0,
            Alpha = 0.25,
            BatchSize = 4,
            Epochs = epochs,
            ValidateAfterEpoch = false,
            OnEpochComplete = (_, loss) => epochLosses.Add(loss),
        };
        var builder = (AiModelBuilder<float, Tensor<float>, Tensor<float>>)new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(optimizer)
            .ConfigureKnowledgeDistillation(kd);
        return (builder, epochLosses);
    }

    [Theory]
    [InlineData(0)]  // full-vocabulary response distillation
    [InlineData(8)]  // sparse Top-K + tail bucket
    public async Task Build_KnowledgeDistillation_ReportsComponentsPerEpochAndPerMonitorInterval(int sparseTopK)
    {
        const int epochs = 4;
        var (builder, epochLosses) = KdBuilder(epochs, numClasses: 32, sparseTopK);
        var monitor = new RecordingMonitor();
        var epochMetrics = new List<IReadOnlyDictionary<string, float>>();
        builder.ConfigureTrainingMonitor(monitor);
        builder.ConfigureTrainingCallback(progress =>
        {
            epochMetrics.Add(progress.Metrics!.ToDictionary(pair => pair.Key, pair => pair.Value));
            return true;
        });
        // The default 70/15/15 split trains on 28 of these 40 rows: 7 full batches of 4 an epoch, so the epoch loss (the
        // mean of the batch means) equals the row mean the components are.
        var (x, y) = Data(rows: 40, inputDim: 12, numClasses: 32);

        var result = await builder.BuildAsync(x, y);

        Assert.False(result.EarlyStopTriggered);
        Assert.Equal(epochs, epochLosses.Count);
        Assert.Equal(epochs, epochMetrics.Count);
        foreach (var m in epochMetrics)
        {
            foreach (var key in new[] { "loss", "kd_soft_kl", "kd_hard_ce", "kd_teacher_entropy", "kd_top1_agreement" })
                Assert.True(m.ContainsKey(key) && IsFiniteSingle(m[key]), $"epoch metrics lack a finite '{key}'");
            Assert.InRange(m["kd_top1_agreement"], 0f, 1f);
            Assert.True(m["kd_teacher_entropy"] > 0f);
            Assert.True(m["kd_soft_kl"] >= 0f);
            Assert.True(m["kd_hard_ce"] > 0f);
            // The epoch loss is the blend of the two terms the components report.
            float blended = 0.75f * m["kd_soft_kl"] + 0.25f * m["kd_hard_ce"];
            Assert.True(Math.Abs(blended - m["loss"]) <= 1e-3f * Math.Max(1f, Math.Abs(m["loss"])),
                $"loss {m["loss"]} vs 0.75 * soft + 0.25 * hard = {blended}");
        }

        // 7 steps an epoch is 28 in all: the default interval of 10 reports at steps 10 and 20.
        var stepHistory = monitor.GetMetricHistory(monitor.SessionId, "train_kd_soft_kl");
        Assert.Equal(new[] { 10, 20 }, stepHistory.Select(h => h.Step).ToArray());
        Assert.Equal(new[] { 10, 20 }, monitor.GetMetricHistory(monitor.SessionId, "train_loss_avg").Select(h => h.Step).ToArray());
        Assert.Equal(epochs, monitor.GetMetricHistory(monitor.SessionId, "kd_top1_agreement").Count);
        // The session closes once, after the final metrics (the KD path used to close it early).
        Assert.Equal(1, monitor.EndSessionCalls);
    }

    [Fact]
    public async Task Build_KnowledgeDistillation_StopsWhenATrainingCallbackAsks()
    {
        var (builder, epochLosses) = KdBuilder(epochs: 6, numClasses: 32, sparseTopK: 0);
        builder.ConfigureTrainingCallback(progress => progress.Epoch < 1);
        var (x, y) = Data(rows: 20, inputDim: 12, numClasses: 32);

        var result = await builder.BuildAsync(x, y);

        Assert.True(result.EarlyStopTriggered);
        Assert.Contains("callback", result.StopReason ?? string.Empty);
        Assert.Equal(2, epochLosses.Count);
    }
}
