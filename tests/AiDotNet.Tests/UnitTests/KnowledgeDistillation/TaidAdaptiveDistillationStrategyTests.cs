using System;
using System.Linq;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.KnowledgeDistillation;

/// <summary>
/// TAID (Shing et al., ICLR 2025): logit-space interpolation, KL invariants, the adaptive schedule and the sparse Top-K
/// tail-bucket variant, all checked against hand computations in double precision.
/// </summary>
public class TaidAdaptiveDistillationStrategyTests
{
    private static Matrix<double> RandomLogits(int rows, int cols, int seed, double scale = 3.0)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var m = new Matrix<double>(rows, cols);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                m[r, c] = (rng.NextDouble() - 0.5) * scale;
        return m;
    }

    private static double[] Softmax(Matrix<double> m, int row, double temperature, Func<int, double>? logits = null)
    {
        int n = m.Columns;
        var z = Enumerable.Range(0, n).Select(c => (logits ?? (j => m[row, j]))(c) / temperature).ToArray();
        double max = z.Max();
        var e = z.Select(v => Math.Exp(v - max)).ToArray();
        double sum = e.Sum();
        return e.Select(v => v / sum).ToArray();
    }

    // T^2 * mean_rows KL(p_t || q_S) with p_t = softmax(((1 - t) z_S + t z_T) / T).
    private static double ReferenceInterpolatedKl(Matrix<double> s, Matrix<double> te, double t, double temperature)
    {
        double total = 0;
        for (int r = 0; r < s.Rows; r++)
        {
            var p = Softmax(s, r, temperature, j => (1 - t) * s[r, j] + t * te[r, j]);
            var q = Softmax(s, r, temperature);
            for (int c = 0; c < s.Columns; c++)
                if (p[c] > 0) total += p[c] * Math.Log(p[c] / q[c]);
        }
        return temperature * temperature * total / s.Rows;
    }

    [Fact]
    public void Gradient_is_the_detached_logit_interpolation_target()
    {
        var s = RandomLogits(3, 7, 1);
        var te = RandomLogits(3, 7, 2);
        const double temperature = 2.0, t = 0.4;
        var strategy = new TaidAdaptiveDistillationStrategy<double>(temperature: temperature, initialInterpolation: t);

        var grad = strategy.ComputeGradient(s, te);
        for (int r = 0; r < s.Rows; r++)
        {
            var q = Softmax(s, r, temperature);
            var pLogit = Softmax(s, r, temperature, j => (1 - t) * s[r, j] + t * te[r, j]);
            var pTea = Softmax(te, r, temperature);
            var qInterpProb = Enumerable.Range(0, s.Columns).Select(c => (1 - t) * q[c] + t * pTea[c]).ToArray();
            double distanceToProbabilitySpace = 0;
            for (int c = 0; c < s.Columns; c++)
            {
                double expected = temperature * (q[c] - pLogit[c]) / s.Rows;
                Assert.Equal(expected, grad[r, c], 10);
                distanceToProbabilitySpace += Math.Abs(temperature * (q[c] - qInterpProb[c]) / s.Rows - grad[r, c]);
            }

            // A probability-space mixture would give a different gradient; the logit-space target is the paper's.
            Assert.True(distanceToProbabilitySpace > 1e-4);
        }
    }

    [Fact]
    public void Loss_is_nonnegative_zero_at_the_teacher_and_matches_forward_kl_at_t_equals_one()
    {
        var s = RandomLogits(4, 9, 3);
        var te = RandomLogits(4, 9, 4);
        foreach (double t in new[] { 0.0, 0.2, 0.5, 0.9 })
        {
            var strategy = new TaidAdaptiveDistillationStrategy<double>(temperature: 1.5, initialInterpolation: t);
            Assert.True(strategy.ComputeLoss(s, te) >= -1e-12);
            Assert.Equal(0.0, strategy.ComputeLoss(te, te), 12);

            // The student matching the teacher up to a per-row constant shift is also a zero of the loss.
            var shifted = new Matrix<double>(te.Rows, te.Columns);
            for (int r = 0; r < te.Rows; r++)
                for (int c = 0; c < te.Columns; c++)
                    shifted[r, c] = te[r, c] + 3.0 * r;
            Assert.Equal(0.0, strategy.ComputeLoss(shifted, te), 10);
        }

        var full = new TaidAdaptiveDistillationStrategy<double>(temperature: 1.5, initialInterpolation: 1.0);
        Assert.Equal(ReferenceInterpolatedKl(s, te, 1.0, 1.5), full.ComputeLoss(s, te), 10);
    }

    [Fact]
    public void Gradient_matches_finite_differences_of_the_reported_loss()
    {
        var s = RandomLogits(2, 6, 5);
        var te = RandomLogits(2, 6, 6);
        var strategy = new TaidAdaptiveDistillationStrategy<double>(temperature: 2.0, initialInterpolation: 0.35);
        var grad = strategy.ComputeGradient(s, te);
        const double h = 1e-6;
        for (int r = 0; r < s.Rows; r++)
            for (int c = 0; c < s.Columns; c++)
            {
                var plus = s.Clone();
                var minus = s.Clone();
                plus[r, c] += h;
                minus[r, c] -= h;
                double numeric = (strategy.ComputeLoss(plus, te) - strategy.ComputeLoss(minus, te)) / (2 * h);
                Assert.Equal(numeric, grad[r, c], 7);
            }
    }

    [Fact]
    public void Schedule_advances_only_on_training_steps_monotonically_within_bounds()
    {
        var strategy = new TaidAdaptiveDistillationStrategy<double>(
            initialInterpolation: 0.3, maxInterpolation: 0.8, interpolationStepRate: 0.2, progressMomentum: 0.5);
        var te = Tensor<double>.FromMatrix(RandomLogits(4, 8, 7));

        // Evaluation never advances the schedule.
        _ = strategy.ComputeLoss(RandomLogits(4, 8, 8), te.ToMatrix());
        _ = strategy.ComputeGradient(RandomLogits(4, 8, 8), te.ToMatrix());
        Assert.Equal(0.3, strategy.CurrentInterpolation);
        Assert.Equal(0, strategy.CompletedSteps);

        double previous = strategy.CurrentInterpolation;
        var rng = RandomHelper.CreateSeededRandom(9);
        for (int step = 0; step < 60; step++)
        {
            // Students alternately closer to and further from the teacher, so the objective goes up and down.
            var s = Tensor<double>.FromMatrix(RandomLogits(4, 8, 100 + step, scale: 1.0 + 5.0 * rng.NextDouble()));
            using (var tape = new GradientTape<double>())
            {
                var loss = strategy.ComputeLossTensor(s, te);
                _ = tape.ComputeGradients(loss, new[] { s });
            }

            Assert.True(strategy.CurrentInterpolation >= previous, $"step {step}: t decreased");
            Assert.InRange(strategy.CurrentInterpolation, 0.3, 0.8);
            previous = strategy.CurrentInterpolation;
        }

        Assert.Equal(60, strategy.CompletedSteps);
        Assert.True(strategy.CurrentInterpolation > 0.3);

        strategy.ResetSchedule();
        Assert.Equal(0.3, strategy.CurrentInterpolation);
    }

    [Fact]
    public void Schedule_follows_algorithm_one_exactly()
    {
        const double t0 = 0.4, alphaT = 0.1, beta = 0.9;
        var strategy = new TaidAdaptiveDistillationStrategy<double>(
            initialInterpolation: t0, interpolationStepRate: alphaT, progressMomentum: beta);
        var teacher = RandomLogits(3, 5, 11);
        var students = new[] { RandomLogits(3, 5, 12), RandomLogits(3, 5, 13), RandomLogits(3, 5, 14) };

        double t = t0, m = 0;
        double? previousJ = null;
        foreach (var s in students)
        {
            double j = ReferenceInterpolatedKl(s, teacher, t, 1.0);
            double delta = previousJ is double prev ? (prev - j) / (prev + 1e-8) : 1.0;
            m = beta * m + (1 - beta) * delta;
            double expectedT = Math.Min(1.0, t + alphaT / (1 + Math.Exp(-m)) * (1 - t));
            previousJ = j;

            var st = Tensor<double>.FromMatrix(s);
            using (var tape = new GradientTape<double>())
                _ = strategy.ComputeLossTensor(st, Tensor<double>.FromMatrix(teacher));
            t = expectedT;
            Assert.Equal(expectedT, strategy.CurrentInterpolation, 12);
        }
    }

    [Fact]
    public void Linear_floor_reaches_t_end_after_total_steps()
    {
        var strategy = new TaidAdaptiveDistillationStrategy<double>(
            initialInterpolation: 0.2, maxInterpolation: 1.0, interpolationStepRate: 1e-6, totalSteps: 4);
        var te = Tensor<double>.FromMatrix(RandomLogits(2, 4, 15));
        for (int i = 0; i < 4; i++)
        {
            var s = Tensor<double>.FromMatrix(RandomLogits(2, 4, 16 + i));
            using var tape = new GradientTape<double>();
            _ = strategy.ComputeLossTensor(s, te);
            Assert.Equal(0.2 + 0.8 * (i + 1) / 4.0, strategy.CurrentInterpolation, 9);
        }
    }

    [Fact]
    public void TopK_loss_is_the_exact_k_plus_one_outcome_kl_with_unrenormalized_targets()
    {
        const int rows = 3, cols = 10, k = 3;
        const double temperature = 1.5, t = 0.6;
        var s = RandomLogits(rows, cols, 21);
        var te = RandomLogits(rows, cols, 22, scale: 6.0);
        var strategy = new TaidAdaptiveDistillationStrategy<double>(temperature: temperature, initialInterpolation: t, topK: k);

        double expected = 0, renormalized = 0;
        for (int r = 0; r < rows; r++)
        {
            var top = Enumerable.Range(0, cols).OrderByDescending(c => te[r, c]).Take(k).ToArray();
            var p = Softmax(s, r, temperature, j => (1 - t) * s[r, j] + t * te[r, j]);
            var q = Softmax(s, r, temperature);
            double mp = top.Sum(c => p[c]), mq = top.Sum(c => q[c]);
            foreach (int c in top)
            {
                expected += p[c] * Math.Log(p[c] / q[c]);
                renormalized += p[c] / mp * Math.Log(p[c] / mp / q[c]);
            }
            expected += (1 - mp) * Math.Log((1 - mp) / (1 - mq));
        }

        expected *= temperature * temperature / rows;
        renormalized *= temperature * temperature / rows;
        double actual = strategy.ComputeLoss(s, te);
        Assert.Equal(expected, actual, 10);
        Assert.True(Math.Abs(actual - renormalized) > 1e-3, "the top-K targets were renormalized");
    }

    [Fact]
    public void TopK_gradient_at_t_one_matches_finite_differences()
    {
        // At t = 1 the target is the teacher alone, so the bucketed KL's finite differences are its exact gradient.
        var s = RandomLogits(2, 8, 31);
        var te = RandomLogits(2, 8, 32, scale: 5.0);
        var strategy = new TaidAdaptiveDistillationStrategy<double>(temperature: 1.3, initialInterpolation: 1.0, topK: 3);
        var grad = strategy.ComputeGradient(s, te);
        const double h = 1e-6;
        for (int r = 0; r < s.Rows; r++)
            for (int c = 0; c < s.Columns; c++)
            {
                var plus = s.Clone();
                var minus = s.Clone();
                plus[r, c] += h;
                minus[r, c] -= h;
                double numeric = (strategy.ComputeLoss(plus, te) - strategy.ComputeLoss(minus, te)) / (2 * h);
                Assert.Equal(numeric, grad[r, c], 7);
            }
    }

    [Fact]
    public void Hard_labels_blend_with_alpha()
    {
        var s = RandomLogits(2, 5, 41);
        var te = RandomLogits(2, 5, 42);
        var labels = new Matrix<double>(2, 5);
        labels[0, 1] = 1;
        labels[1, 3] = 1;
        var soft = new TaidAdaptiveDistillationStrategy<double>(alpha: 0.0).ComputeLoss(s, te);
        var blended = new TaidAdaptiveDistillationStrategy<double>(alpha: 0.25).ComputeLoss(s, te, labels);
        double ce = 0;
        for (int r = 0; r < 2; r++)
        {
            var q = Softmax(s, r, 1.0);
            ce -= Math.Log(q[r == 0 ? 1 : 3]);
        }
        Assert.Equal(0.25 * ce / 2 + 0.75 * soft, blended, 10);
    }

    [Fact]
    public void Constructor_rejects_out_of_range_schedules()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new TaidAdaptiveDistillationStrategy<double>(initialInterpolation: 1.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TaidAdaptiveDistillationStrategy<double>(initialInterpolation: 0.5, maxInterpolation: 0.4));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TaidAdaptiveDistillationStrategy<double>(interpolationStepRate: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TaidAdaptiveDistillationStrategy<double>(progressMomentum: 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TaidAdaptiveDistillationStrategy<double>(topK: -1));
    }
}
