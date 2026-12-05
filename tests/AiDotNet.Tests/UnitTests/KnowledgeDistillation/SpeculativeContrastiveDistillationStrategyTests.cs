using System;
using System.Linq;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.KnowledgeDistillation;

/// <summary>
/// Speculative (teacher top-K verification, Xu et al. ICLR 2025) contrastive skew-KL (DistiLLM-2, Ko et al. ICML 2025)
/// distillation, checked against hand computations in double precision.
/// </summary>
public class SpeculativeContrastiveDistillationStrategyTests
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

    private static double[] Softmax(Matrix<double> m, int row, double temperature)
    {
        var z = Enumerable.Range(0, m.Columns).Select(c => m[row, c] / temperature).ToArray();
        double max = z.Max();
        var e = z.Select(v => Math.Exp(v - max)).ToArray();
        double sum = e.Sum();
        return e.Select(v => v / sum).ToArray();
    }

    private static double Kl(double[] a, double[] b) => a.Select((v, i) => v > 0 ? v * Math.Log(v / b[i]) : 0.0).Sum();

    private static double Reference(Matrix<double> s, Matrix<double> te, double temperature, int acceptK, double a, double beta, int topK)
    {
        double total = 0;
        for (int r = 0; r < s.Rows; r++)
        {
            var p = Softmax(te, r, temperature);
            var q = Softmax(s, r, temperature);
            var fwdMix = p.Select((v, i) => a * v + (1 - a) * q[i]).ToArray();
            var revMix = p.Select((v, i) => (1 - a) * v + a * q[i]).ToArray();
            double skl;
            if (topK > 0)
            {
                var top = Enumerable.Range(0, s.Columns).OrderByDescending(c => te[r, c]).Take(topK).ToArray();
                double mp = top.Sum(c => p[c]), mm = top.Sum(c => fwdMix[c]);
                skl = top.Sum(c => p[c] * Math.Log(p[c] / fwdMix[c])) + (1 - mp) * Math.Log((1 - mp) / (1 - mm));
            }
            else
            {
                skl = Kl(p, fwdMix);
            }

            int proposal = Enumerable.Range(0, s.Columns).OrderByDescending(c => s[r, c]).First();
            bool accepted = Enumerable.Range(0, s.Columns).OrderByDescending(c => te[r, c]).Take(acceptK).Contains(proposal);
            total += (1 - beta) * skl + (accepted ? beta * Kl(q, revMix) : 0.0);
        }
        return temperature * temperature * total / s.Rows;
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void Loss_matches_the_hand_computed_contrastive_skew_kl(int topK)
    {
        var s = RandomLogits(6, 9, 1);
        var te = RandomLogits(6, 9, 2, scale: 5.0);
        var strategy = new SpeculativeContrastiveDistillationStrategy<double>(
            temperature: 1.7, acceptanceTopK: 3, skew: 0.2, reverseWeight: 0.6, topK: topK);
        Assert.Equal(Reference(s, te, 1.7, 3, 0.2, 0.6, topK), strategy.ComputeLoss(s, te), 10);
    }

    [Fact]
    public void TopK_forward_term_keeps_the_teacher_probabilities_unrenormalized()
    {
        var s = RandomLogits(4, 12, 3);
        var te = RandomLogits(4, 12, 4, scale: 4.0);
        var strategy = new SpeculativeContrastiveDistillationStrategy<double>(skew: 0.1, reverseWeight: 0.0, topK: 2);
        double actual = strategy.ComputeLoss(s, te);

        double renormalized = 0;
        for (int r = 0; r < s.Rows; r++)
        {
            var p = Softmax(te, r, 1.0);
            var q = Softmax(s, r, 1.0);
            var top = Enumerable.Range(0, 12).OrderByDescending(c => te[r, c]).Take(2).ToArray();
            double mp = top.Sum(c => p[c]);
            foreach (int c in top)
            {
                double target = p[c] / mp;
                renormalized += target * Math.Log(target / (0.1 * p[c] + 0.9 * q[c]));
            }
        }
        renormalized /= s.Rows;

        Assert.Equal(Reference(s, te, 1.0, 25, 0.1, 0.0, 2), actual, 10);
        Assert.True(Math.Abs(actual - renormalized) > 1e-3, "the top-K targets were renormalized");
    }

    [Fact]
    public void Rejected_proposals_receive_no_reverse_term_and_accepted_ones_do()
    {
        // Row 0: the student's proposal (class 0) is the teacher's best class -> accepted.
        // Row 1: the student's proposal (class 4) is the teacher's worst class -> rejected with acceptanceTopK = 2.
        var te = new Matrix<double>(new double[,] { { 3, 2, 1, 0, -1 }, { 3, 2, 1, 0, -1 } });
        var s = new Matrix<double>(new double[,] { { 2, 0, 0, 0, 0 }, { 0, 0, 0, 0, 2 } });
        var reverseOnly = new SpeculativeContrastiveDistillationStrategy<double>(acceptanceTopK: 2, skew: 0.3, reverseWeight: 1.0);

        double loss = reverseOnly.ComputeLoss(s, te);
        var p = Softmax(te, 0, 1.0);
        var q = Softmax(s, 0, 1.0);
        double expectedRow0 = Kl(q, p.Select((v, i) => 0.7 * v + 0.3 * q[i]).ToArray());
        Assert.Equal(expectedRow0 / 2, loss, 12);
        Assert.Equal(0.5, reverseOnly.LastAcceptanceRate, 12);

        // The rejected row has no gradient at all from the reverse-only objective.
        var grad = reverseOnly.ComputeGradient(s, te);
        for (int c = 0; c < 5; c++)
            Assert.Equal(0.0, grad[1, c], 14);
        Assert.Contains(Enumerable.Range(0, 5), c => Math.Abs(grad[0, c]) > 1e-6);
    }

    [Fact]
    public void Reverse_term_is_bounded_by_minus_log_skew()
    {
        // The teacher puts essentially no mass where the student is confident.
        var te = new Matrix<double>(new double[,] { { 40, -40, -40, -40 }, { -40, 40, -40, -40 } });
        var s = new Matrix<double>(new double[,] { { -30, 30, 30, -30 }, { 30, -30, -30, 30 } });
        foreach (double a in new[] { 0.01, 0.1, 0.5 })
        {
            var strategy = new SpeculativeContrastiveDistillationStrategy<double>(acceptanceTopK: 4, skew: a, reverseWeight: 1.0);
            double loss = strategy.ComputeLoss(s, te);
            Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
            Assert.InRange(loss, 0.0, -Math.Log(a) + 1e-9);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void Gradient_matches_finite_differences(int topK)
    {
        var s = RandomLogits(3, 7, 5);
        var te = RandomLogits(3, 7, 6, scale: 4.0);
        var strategy = new SpeculativeContrastiveDistillationStrategy<double>(
            temperature: 1.4, acceptanceTopK: 3, skew: 0.15, reverseWeight: 0.5, topK: topK);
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
    public void Loss_is_zero_with_zero_gradient_when_the_student_matches_the_teacher()
    {
        var te = RandomLogits(4, 6, 7);
        var strategy = new SpeculativeContrastiveDistillationStrategy<double>(acceptanceTopK: 2, topK: 2);
        Assert.Equal(0.0, strategy.ComputeLoss(te, te), 12);
        var grad = strategy.ComputeGradient(te, te);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 6; c++)
                Assert.Equal(0.0, grad[r, c], 10);
        Assert.Equal(1.0, strategy.LastAcceptanceRate, 12);
    }

    [Fact]
    public void Constructor_rejects_invalid_arguments()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new SpeculativeContrastiveDistillationStrategy<double>(acceptanceTopK: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SpeculativeContrastiveDistillationStrategy<double>(skew: 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SpeculativeContrastiveDistillationStrategy<double>(skew: 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SpeculativeContrastiveDistillationStrategy<double>(reverseWeight: 1.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SpeculativeContrastiveDistillationStrategy<double>(topK: -1));
    }
}
