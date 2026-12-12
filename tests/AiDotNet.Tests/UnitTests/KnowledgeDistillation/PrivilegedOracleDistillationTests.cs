using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.KnowledgeDistillation.Teachers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.KnowledgeDistillation;

/// <summary>
/// Learning using privileged information for an "oracle sees the future price, student is causal" trading task:
/// a trunk-plus-capped-residual teacher (Vapnik and Vashist 2009; Lopez-Paz et al. 2016) distilled with ADVISOR
/// weighting (Weihs et al. 2021).
/// </summary>
public class PrivilegedOracleDistillationTests
{
    private const int Sell = 0;
    private const int Buy = 1;

    /// <summary>
    /// The market: x = (x1, x2) uniform on [-1, 1]^2 is what the student sees; x* is the next return, which the oracle
    /// sees. Where x1 &gt; 0 the return is sign(x2), so the oracle's call is inferable from x. Where x1 &lt;= 0 it is +1
    /// with probability 0.7 and -3 otherwise, independent of x: the oracle's call is not inferable, buying is right 70%
    /// of the time and still loses on average (0.7 - 0.9 = -0.2), so the causally optimal call there is to sell.
    /// </summary>
    private sealed class Market
    {
        public Market(int rows, int seed)
        {
            var rng = RandomHelper.CreateSeededRandom(seed);
            var x = new double[rows * 2];
            var xStar = new double[rows];
            var labels = new double[rows * 2];
            var rewards = new double[rows * 2];
            Returns = new double[rows];
            for (int i = 0; i < rows; i++)
            {
                double x1 = 2.0 * rng.NextDouble() - 1.0;
                double x2 = 2.0 * rng.NextDouble() - 1.0;
                double ret = x1 > 0.0
                    ? (x2 > 0.0 ? 1.0 : -1.0)
                    : (rng.NextDouble() < 0.7 ? 1.0 : -3.0);
                x[2 * i] = x1;
                x[2 * i + 1] = x2;
                xStar[i] = ret / 3.0;
                Returns[i] = ret;
                labels[2 * i + (ret > 0.0 ? Buy : Sell)] = 1.0;
                rewards[2 * i + Sell] = -ret;
                rewards[2 * i + Buy] = ret;
            }

            Observable = new Tensor<double>(x, new[] { rows, 2 });
            Privileged = new Tensor<double>(xStar, new[] { rows, 1 });
            Labels = new Tensor<double>(labels, new[] { rows, 2 });
            Rewards = new Tensor<double>(rewards, new[] { rows, 2 });
        }

        public Tensor<double> Observable { get; }
        public Tensor<double> Privileged { get; }
        public Tensor<double> Labels { get; }
        public Tensor<double> Rewards { get; }
        public double[] Returns { get; }

        /// <summary>The mean profit of trading the student's argmax call on every row.</summary>
        public double MeanProfit(NeuralNetwork<double> student) => MeanProfit(student.Predict(Observable));

        /// <summary>The mean profit of trading the argmax of <paramref name="logits"/> on every row.</summary>
        public double MeanProfit(Tensor<double> logits)
        {
            double total = 0.0;
            for (int i = 0; i < Returns.Length; i++)
            {
                bool buy = logits[i, Buy] > logits[i, Sell];
                total += buy ? Returns[i] : -Returns[i];
            }

            return total / Returns.Length;
        }
    }

    // Every student starts from the same explicit initialization, so the profit comparison is between losses only.
    private static NeuralNetwork<double> Student() =>
        new(new NeuralNetworkArchitecture<double>(inputFeatures: 2, outputSize: 2) { RandomSeed = 17 });

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> StudentOptimizer() =>
        new(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 3e-3,
            UseAdaptiveLearningRate = false,
        });

    private static PrivilegedDistillationOptions Schedule(int seed) => new()
    {
        TeacherEpochs = 60,
        ProbeWarmupEpochs = 40,
        StudentEpochs = 40,
        BatchSize = 64,
        Seed = seed,
    };

    // The same minibatch schedule as the facade, for the baselines that do not use it.
    private static void TrainBaseline(NeuralNetwork<double> student, Tensor<double> x, int epochs, int seed,
        Func<Tensor<int>, Tensor<double>, Tensor<double>> loss)
    {
        var engine = AiDotNetEngine.Current;
        var optimizer = StudentOptimizer();
        var rng = RandomHelper.CreateSeededRandom(seed);
        int rows = x.Shape[0];
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            var order = Enumerable.Range(0, rows).OrderBy(_ => rng.Next()).ToArray();
            for (int start = 0; start < rows; start += 64)
            {
                var batch = order.Skip(start).Take(64).ToArray();
                var indices = new Tensor<int>(batch, new[] { batch.Length });
                var xb = engine.TensorIndexSelect(x, indices, 0);
                student.TrainWithCustomLoss(xb, prediction => loss(indices, prediction), optimizer);
            }
        }
    }

    [Fact(Timeout = 600000)]
    [Trait("category", "unit")]
    public async Task Advisor_student_beats_hard_label_and_full_imitation_students_on_held_out_profit()
    {
        await Task.Yield();
        var train = new Market(2000, seed: 1);
        var test = new Market(4000, seed: 2);
        var engine = AiDotNetEngine.Current;

        var teacher = new PrivilegedResidualTeacherModel<double>(
            observableInputSize: 2, privilegedInputSize: 1, outputDimension: 2, learningRate: 1e-2, seed: 3);
        var strategy = new AdvisorDistillationStrategy<double>(
            probe: new MlpImitationGapProbe<double>(learningRate: 1e-2, seed: 4),
            taskLoss: new ExpectedRewardTaskLoss<double>());
        var trainer = new PrivilegedDistillationTrainer<double>(teacher, strategy, Schedule(5));
        trainer.FitTeacher(train.Observable, train.Privileged, train.Labels);

        // The oracle must actually be an oracle on held-out data, or the comparison below means nothing.
        var oracle = teacher.GetPrivilegedLogits(test.Observable, test.Privileged);
        int oracleRight = Enumerable.Range(0, test.Returns.Length)
            .Count(i => (oracle[i, Buy] > oracle[i, Sell]) == (test.Returns[i] > 0.0));
        Assert.True(oracleRight > 0.98 * test.Returns.Length, $"Oracle accuracy {oracleRight}/{test.Returns.Length}.");

        var advisor = Student();
        trainer.DistillStudent(advisor, train.Observable, train.Privileged, train.Rewards, StudentOptimizer());

        var teacherLogits = teacher.GetPrivilegedLogits(train.Observable, train.Privileged);
        var hardLabel = Student();
        TrainBaseline(hardLabel, train.Observable, 40, 6, (rows, prediction) =>
        {
            var y = engine.TensorIndexSelect(train.Labels, rows, 0);
            var logProbs = engine.TensorLogSoftmax(prediction, 1);
            return engine.TensorMultiplyScalar(
                engine.ReduceSum(engine.TensorMultiply(y, logProbs), new[] { 0, 1 }, keepDims: false), -1.0 / rows.Length);
        });

        // Full imitation: Hinton distillation at temperature 1 with no hard-label term, the mean KL(teacher || student)
        // of the teacher's privileged calls, written in engine primitives.
        var fullImitation = Student();
        TrainBaseline(fullImitation, train.Observable, 40, 6, (rows, prediction) =>
        {
            var teacherRows = engine.TensorIndexSelect(teacherLogits, rows, 0);
            var teacherLogProbs = engine.TensorLogSoftmax(teacherRows, 1);
            var kl = engine.TensorMultiply(
                engine.TensorExp(teacherLogProbs),
                engine.TensorSubtract(teacherLogProbs, engine.TensorLogSoftmax(prediction, 1)));
            return engine.TensorMultiplyScalar(engine.ReduceSum(kl, new[] { 0, 1 }, keepDims: false), 1.0 / rows.Length);
        });

        double advisorProfit = test.MeanProfit(advisor);
        double hardProfit = test.MeanProfit(hardLabel);
        double imitationProfit = test.MeanProfit(fullImitation);

        // Causal optimum: 0.5 * 1 + 0.5 * 0.2 = 0.6; copying the oracle where it cannot be copied: 0.5 - 0.1 = 0.4.
        Assert.True(advisorProfit > hardProfit + 0.1,
            $"ADVISOR {advisorProfit:F3} vs hard-label {hardProfit:F3} (imitation {imitationProfit:F3}).");
        Assert.True(advisorProfit > imitationProfit + 0.1,
            $"ADVISOR {advisorProfit:F3} vs full imitation {imitationProfit:F3} (hard-label {hardProfit:F3}).");
        Assert.True(advisorProfit > 0.5, $"ADVISOR profit {advisorProfit:F3} is below the causal optimum's range.");
    }

    [Fact(Timeout = 600000)]
    [Trait("category", "unit")]
    public async Task Advisor_weight_goes_to_zero_when_the_privileged_input_is_noise_relative_to_x()
    {
        await Task.Yield();
        double MeanHeldOutWeight(bool inferable)
        {
            Tensor<double>[] Data(int rows, int seed)
            {
                var rng = RandomHelper.CreateSeededRandom(seed);
                var x = new double[rows * 2];
                var xStar = new double[rows];
                var labels = new double[rows * 2];
                for (int i = 0; i < rows; i++)
                {
                    x[2 * i] = 2.0 * rng.NextDouble() - 1.0;
                    x[2 * i + 1] = 2.0 * rng.NextDouble() - 1.0;

                    // Noise case: x* is drawn independently of x. Control: x* is a function of x.
                    xStar[i] = inferable ? x[2 * i] : 2.0 * rng.NextDouble() - 1.0;
                    labels[2 * i + (xStar[i] > 0.0 ? 1 : 0)] = 1.0;
                }

                return new[]
                {
                    new Tensor<double>(x, new[] { rows, 2 }),
                    new Tensor<double>(xStar, new[] { rows, 1 }),
                    new Tensor<double>(labels, new[] { rows, 2 }),
                };
            }

            var train = Data(2000, 11);
            var test = Data(2000, 12);
            var teacher = new PrivilegedResidualTeacherModel<double>(2, 1, 2, learningRate: 1e-2, seed: 13);
            var strategy = new AdvisorDistillationStrategy<double>(probe: new MlpImitationGapProbe<double>(learningRate: 1e-2, seed: 14));
            var trainer = new PrivilegedDistillationTrainer<double>(teacher, strategy, new PrivilegedDistillationOptions
            {
                TeacherEpochs = 60,
                ProbeWarmupEpochs = 0,
                StudentEpochs = 0,
                Seed = 15,
            });
            trainer.FitTeacher(train[0], train[1], train[2]);

            var engine = AiDotNetEngine.Current;
            var teacherLogits = teacher.GetPrivilegedLogits(train[0], train[1]);
            var rng = RandomHelper.CreateSeededRandom(16);
            for (int epoch = 0; epoch < 40; epoch++)
            {
                var order = Enumerable.Range(0, 2000).OrderBy(_ => rng.Next()).ToArray();
                for (int start = 0; start < 2000; start += 64)
                {
                    var batch = order.Skip(start).Take(64).ToArray();
                    var idx = new Tensor<int>(batch, new[] { batch.Length });
                    strategy.FitProbe(engine.TensorIndexSelect(train[0], idx, 0), engine.TensorIndexSelect(teacherLogits, idx, 0));
                }
            }

            var weights = trainer.ComputeImitationWeights(test[0], test[1]);
            Assert.All(weights.ToArray(), w => Assert.InRange(w, 0.0, 1.0));
            return weights.ToArray().Average();
        }

        double noise = MeanHeldOutWeight(inferable: false);
        double control = MeanHeldOutWeight(inferable: true);
        Assert.True(noise < 0.05, $"Mean ADVISOR weight with noise x* is {noise:F4}; it should be near 0.");
        Assert.True(control > 0.5, $"Mean ADVISOR weight with inferable x* is {control:F4}; it should stay high.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Teacher_exposes_observable_soft_targets_separately_and_caps_the_residual()
    {
        var teacher = new PrivilegedResidualTeacherModel<double>(2, 1, 2, residualOutputBound: 0.5, learningRate: 1e-2, seed: 21);
        var market = new Market(512, seed: 22);
        for (int i = 0; i < 200; i++)
            teacher.TrainStep(market.Observable, market.Privileged, market.Labels);

        var observable = teacher.GetObservableLogits(market.Observable);
        var full = teacher.GetPrivilegedLogits(market.Observable, market.Privileged);
        var residual = teacher.GetPrivilegedResidual(market.Observable, market.Privileged);

        Assert.Equal(observable.ToArray(), teacher.GetLogits(market.Observable).ToArray());
        for (int i = 0; i < full.Length; i++)
        {
            Assert.InRange(Math.Abs(residual.GetFlat(i)), 0.0, 0.5);
            Assert.Equal(observable.GetFlat(i) + residual.GetFlat(i), full.GetFlat(i), 10);
        }

        Assert.Throws<ArgumentException>(() => teacher.GetPrivilegedLogits(market.Observable, market.Observable));
        Assert.Throws<ArgumentOutOfRangeException>(() => new PrivilegedResidualTeacherModel<double>(2, 1, 2, residualOutputBound: 0.0));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Advisor_loss_without_features_is_temperature_scaled_distillation()
    {
        var student = new Tensor<double>(new[] { 0.2, -0.4, 1.0, 0.3, 0.0, -1.0 }, new[] { 2, 3 });
        var teacher = new Tensor<double>(new[] { 1.0, 0.0, -1.0, -0.5, 0.5, 2.0 }, new[] { 2, 3 });
        var advisor = new AdvisorDistillationStrategy<double>(temperature: 2.0);
        var hinton = new DistillationLoss<double>(temperature: 2.0, alpha: 0.0);

        Assert.Equal(hinton.ComputeLossTensor(student, teacher).GetFlat(0), advisor.ComputeLossTensor(student, teacher).GetFlat(0), 10);
        Assert.Equal(0.0, advisor.ComputeLossTensor(teacher, teacher).GetFlat(0), 10);

        // With features and labels, a weight of exp(-alpha * gap) splits imitation from the task loss.
        var features = new Tensor<double>(new[] { 1.0, 0.0, 0.0, 1.0 }, new[] { 2, 2 });
        var labels = new Tensor<double>(new[] { 0.0, 0.0, 1.0, 1.0, 0.0, 0.0 }, new[] { 2, 3 });
        var loss = advisor.ComputeWeightedLoss(student, teacher, features, labels).GetFlat(0);
        var weights = advisor.LastImitationWeights;
        Assert.NotNull(weights);
        double expected = 0.0;
        for (int r = 0; r < 2; r++)
        {
            double kl = 4.0 * Kl(Row(teacher, r, 2.0), Row(student, r, 2.0));
            double ce = -Math.Log(Row(student, r, 1.0)[r == 0 ? 2 : 0]);
            double w = weights is null ? double.NaN : weights.GetFlat(r);
            expected += w * kl + (1.0 - w) * ce;
        }

        Assert.Equal(expected / 2.0, loss, 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Advisor_imitation_weights_outlive_the_step_arena()
    {
        var student = new Tensor<double>(new[] { 0.2, -0.4, 1.0, 0.3, 0.0, -1.0 }, new[] { 2, 3 });
        var teacher = new Tensor<double>(new[] { 1.0, 0.0, -1.0, -0.5, 0.5, 2.0 }, new[] { 2, 3 });
        var features = new Tensor<double>(new[] { 1.0, 0.0, 0.0, 1.0 }, new[] { 2, 2 });
        var labels = new Tensor<double>(new[] { 0.0, 0.0, 1.0, 1.0, 0.0, 0.0 }, new[] { 2, 3 });
        var advisor = new AdvisorDistillationStrategy<double>(temperature: 2.0);

        double[] during;
        using (TensorArena.Create())
        {
            advisor.ComputeWeightedLoss(student, teacher, features, labels);
            during = advisor.LastImitationWeights!.ToArray();
        }

        // A second arena reissues the first one's buffers; the weights must not be among them.
        using (TensorArena.Create())
        {
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            for (int i = 0; i < 8; i++) engine.TensorAddScalar(Tensor<double>.CreateDefault(new[] { 2 }, 0.0), 123.0);
            Assert.Equal(during, advisor.LastImitationWeights!.ToArray());
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Options_reject_invalid_schedule_counts_whenever_they_are_set()
    {
        var options = new PrivilegedDistillationOptions { TeacherEpochs = 0, ProbeWarmupEpochs = 0, ProbeStepsPerBatch = 0, StudentEpochs = 0 };
        Assert.Throws<ArgumentOutOfRangeException>(() => options.TeacherEpochs = -1);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.ProbeWarmupEpochs = -1);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.ProbeStepsPerBatch = -1);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.StudentEpochs = -1);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.BatchSize = 0);
        Assert.Equal(0, options.TeacherEpochs);
        Assert.Equal(64, options.BatchSize);
    }

    private static double[] Row(Tensor<double> logits, int row, double temperature)
    {
        var z = Enumerable.Range(0, 3).Select(c => logits[row, c] / temperature).ToArray();
        double max = z.Max();
        double sum = z.Sum(v => Math.Exp(v - max));
        return z.Select(v => Math.Exp(v - max) / sum).ToArray();
    }

    private static double Kl(double[] p, double[] q) => p.Select((v, i) => v * Math.Log(v / q[i])).Sum();

    [Fact]
    [Trait("category", "unit")]
    public void Advisor_and_task_losses_reject_inputs_that_would_broadcast_or_train_nothing()
    {
        var logits = new Tensor<double>(new[] { 0.2, -0.4, 1.0, 0.3 }, new[] { 2, 2 });
        var features = new Tensor<double>(new[] { 1.0, 0.0, 0.0, 1.0 }, new[] { 2, 2 });

        // A [rows, 1] target would broadcast across actions.
        var column = new Tensor<double>(new[] { 1.0, -1.0 }, new[] { 2, 1 });
        Assert.Throws<ArgumentException>(() => new ExpectedRewardTaskLoss<double>().ComputePerSample(logits, column));
        Assert.Throws<ArgumentException>(() => new HardLabelTaskLoss<double>().ComputePerSample(logits, column));

        // One output: a one-class softmax is constant.
        var advisor = new AdvisorDistillationStrategy<double>(probe: new MlpImitationGapProbe<double>(seed: 1));
        var single = new Tensor<double>(new[] { 0.5, 0.1 }, new[] { 2, 1 });
        Assert.Throws<ArgumentException>(() => advisor.ComputeLossTensor(single, single));

        // Class indices: out of range is rejected, one index per row is accepted and equals the one-hot targets.
        var blended = new AdvisorDistillationStrategy<double>(alpha: 0.5);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            blended.ComputeLossTensor(logits, logits, trueLabelIndices: new Tensor<int>(new[] { 0, 2 }, new[] { 2 })));
        var asIndices = blended.ComputeLossTensor(logits, logits, new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 2, 1 })).GetFlat(0);
        var asOneHot = blended.ComputeLossTensor(logits, logits, new Tensor<double>(new[] { 0.0, 1.0, 1.0, 0.0 }, new[] { 2, 2 })).GetFlat(0);
        Assert.Equal(asOneHot, asIndices, 10);

        // Rewards are not hard labels: a hard-label blend with the expected-reward loss is rejected, alpha 0 works.
        var rewards = new Tensor<double>(new[] { -1.0, 1.0, 1.0, -1.0 }, new[] { 2, 2 });
        var rewardBlend = new AdvisorDistillationStrategy<double>(alpha: 1.0,
            probe: new MlpImitationGapProbe<double>(seed: 2), taskLoss: new ExpectedRewardTaskLoss<double>());
        Assert.Throws<InvalidOperationException>(() => rewardBlend.ComputeWeightedLoss(logits, logits, features, rewards));
        Assert.Null(rewardBlend.LastImitationWeights);
        var rewardOnly = new AdvisorDistillationStrategy<double>(alpha: 0.0,
            probe: new MlpImitationGapProbe<double>(seed: 2), taskLoss: new ExpectedRewardTaskLoss<double>());
        rewardOnly.ComputeWeightedLoss(logits, logits, features, rewards);
        Assert.NotNull(rewardOnly.LastImitationWeights);

        // A residual bound whose reciprocal overflows is rejected.
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new PrivilegedResidualTeacherModel<double>(2, 1, 2, residualOutputBound: double.Epsilon));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Trainer_checks_task_target_width_before_the_probe_changes_and_rejects_non_finite_objectives()
    {
        var market = new Market(64, seed: 21);
        var teacher = new PrivilegedResidualTeacherModel<double>(2, 1, 2, seed: 22);
        var probe = new MlpImitationGapProbe<double>(seed: 23);
        var strategy = new AdvisorDistillationStrategy<double>(probe: probe);
        var trainer = new PrivilegedDistillationTrainer<double>(teacher, strategy, new PrivilegedDistillationOptions
        {
            TeacherEpochs = 0, ProbeWarmupEpochs = 2, StudentEpochs = 1, Seed = 24,
        });

        var narrow = new Tensor<double>(new double[64], new[] { 64, 1 });
        Assert.Throws<ArgumentException>(() => trainer.DistillStudent(Student(), market.Observable, market.Privileged, narrow));
        Assert.Null(strategy.LastImitationWeights);
        Assert.Throws<NotSupportedException>(() => ((System.Collections.Generic.IList<int>)probe.HiddenWidths)[0] = 0);

        var badTargets = market.Labels.Clone();
        badTargets[0, 0] = double.NaN;
        var nanTrainer = new PrivilegedDistillationTrainer<double>(teacher, strategy, new PrivilegedDistillationOptions
        {
            TeacherEpochs = 1, Seed = 25,
        });
        Assert.Throws<InvalidOperationException>(() => nanTrainer.FitTeacher(market.Observable, market.Privileged, badTargets));
    }

    /// <summary>
    /// The facade: ConfigureKnowledgeDistillation with a privileged teacher and ConfigureDistillationStrategy with
    /// ADVISOR. The privileged feature travels as the input's last column; the built student reads only x.
    /// </summary>
    [Fact(Timeout = 600000)]
    [Trait("category", "unit")]
    public async Task AiModelBuilder_distills_a_privileged_teacher_into_a_student_that_reads_only_x()
    {
        await Task.Yield();
        var train = new Market(2000, seed: 1);
        var test = new Market(4000, seed: 2);
        var engine = AiDotNetEngine.Current;
        var x = engine.TensorConcatenate(new[] { train.Observable, train.Privileged }, 1);

        var teacher = new PrivilegedResidualTeacherModel<double>(
            observableInputSize: 2, privilegedInputSize: 1, outputDimension: 2, learningRate: 1e-2, seed: 3);
        // As in the paper's setup above: the oracle teacher is trained on the labels first, and the student's fallback
        // task loss is the expected reward of each position, so the build's targets are the per-action rewards and
        // the teacher is not retrained (TeacherEpochs = 0).
        new PrivilegedDistillationTrainer<double>(teacher, new AdvisorDistillationStrategy<double>(), Schedule(5))
            .FitTeacher(train.Observable, train.Privileged, train.Labels);
        var strategy = new AdvisorDistillationStrategy<double>(
            probe: new MlpImitationGapProbe<double>(learningRate: 1e-2, seed: 4),
            taskLoss: new ExpectedRewardTaskLoss<double>());
        var student = Student();
        var schedule = Schedule(5);
        schedule.TeacherEpochs = 0;

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(StudentOptimizer())
            .ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>>
            {
                PrivilegedTeacher = teacher,
                PrivilegedFeatureCount = 1,
                PrivilegedDistillation = schedule,
            })
            .ConfigureDistillationStrategy(strategy)
            .BuildAsync(x, train.Rewards);

        // The teacher reads the privileged column: it is an oracle on held-out data.
        var oracle = teacher.GetPrivilegedLogits(test.Observable, test.Privileged);
        int oracleRight = Enumerable.Range(0, test.Returns.Length)
            .Count(i => (oracle[i, Buy] > oracle[i, Sell]) == (test.Returns[i] > 0.0));
        Assert.True(oracleRight > 0.98 * test.Returns.Length, $"Oracle accuracy {oracleRight}/{test.Returns.Length}.");

        // The student was distilled with per-sample imitation weights on the training rows, and predicts from x alone.
        Assert.NotNull(strategy.LastImitationWeights);
        // Through the result, so the build's input preprocessing applies as it did in training.
        double profit = test.MeanProfit(result.Predict(test.Observable));
        Assert.True(profit > 0.5, $"Student profit {profit:F3} through the builder is below the causal optimum's range.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Privileged_options_must_name_both_the_teacher_and_its_columns()
    {
        var teacher = new PrivilegedResidualTeacherModel<double>(2, 1, 2, seed: 3);
        var withoutColumns = new KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> { PrivilegedTeacher = teacher };
        Assert.Throws<ArgumentException>(() => withoutColumns.Validate());
        var withoutTeacher = new KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> { PrivilegedFeatureCount = 1 };
        Assert.Throws<ArgumentException>(() => withoutTeacher.Validate());
    }
}
