using System;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Teachers;
using AiDotNet.ReinforcementLearning.RewardShaping;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// Potential-based reward shaping with a privileged teacher's value as the potential (Ng, Harada and Russell 1999).
/// </summary>
public class PotentialBasedRewardShapingTests
{
    // A chain of 8 states; 0 and 7 are terminal. Action 0 moves left, 1 moves right; the step cost is 0.05, entering
    // state 0 pays 0.5 and entering state 7 pays 1. With gamma 0.8 the optimal policy goes left near the left end and
    // right elsewhere, so it is not a constant policy that any potential would trivially preserve.
    private const int States = 8;
    private const double Gamma = 0.8;

    private static (int Next, double Reward, bool Done) Step(int s, int a)
    {
        int next = a == 0 ? s - 1 : s + 1;
        double reward = -0.05 + (next == 0 ? 0.5 : 0.0) + (next == States - 1 ? 1.0 : 0.0);
        return (next, reward, next == 0 || next == States - 1);
    }

    private static double[,] ValueIteration(Func<int, int, double> reward)
    {
        var q = new double[States, 2];
        for (int iter = 0; iter < 2000; iter++)
        {
            var next = new double[States, 2];
            for (int s = 1; s < States - 1; s++)
            {
                for (int a = 0; a < 2; a++)
                {
                    var (s2, _, done) = Step(s, a);
                    double v = done ? 0.0 : Math.Max(q[s2, 0], q[s2, 1]);
                    next[s, a] = reward(s, a) + Gamma * v;
                }
            }

            q = next;
        }

        return q;
    }

    private static Tensor<double> Obs(int s) => new(new[] { s / 7.0 }, new[] { 1, 1 });

    private static Tensor<double> Priv(int s) => new(new[] { Math.Sin(1.3 * s) }, new[] { 1, 1 });

    [Fact]
    [Trait("category", "unit")]
    public void Shaping_with_a_privileged_teacher_value_leaves_the_optimal_policy_unchanged()
    {
        // An arbitrary teacher value: trained briefly toward random targets, so the potential is far from V*.
        var teacher = new PrivilegedResidualValueTeacherModel<double>(1, 1, learningRate: 1e-2, seed: 31);
        var rng = RandomHelper.CreateSeededRandom(32);
        var obs = new Tensor<double>(Enumerable.Range(0, States).Select(s => s / 7.0).ToArray(), new[] { States, 1 });
        var priv = new Tensor<double>(Enumerable.Range(0, States).Select(s => Math.Sin(1.3 * s)).ToArray(), new[] { States, 1 });
        var targets = new Tensor<double>(Enumerable.Range(0, States).Select(_ => 4.0 * rng.NextDouble() - 2.0).ToArray(), new[] { States, 1 });
        for (int i = 0; i < 300; i++)
            teacher.TrainStep(obs, priv, targets);

        var potential = new TeacherValuePotential<double>(teacher);
        var shaper = new PotentialBasedRewardShaper<double>(potential, Gamma);

        var shaped = new double[States, 2];
        double maxChange = 0.0;
        for (int s = 1; s < States - 1; s++)
        {
            for (int a = 0; a < 2; a++)
            {
                var (s2, r, done) = Step(s, a);
                var result = shaper.Shape(
                    new Tensor<double>(new[] { r }, new[] { 1 }), Obs(s), Obs(s2),
                    new Tensor<double>(new[] { done ? 1.0 : 0.0 }, new[] { 1 }), Priv(s), Priv(s2));
                shaped[s, a] = result.GetFlat(0);
                maxChange = Math.Max(maxChange, Math.Abs(shaped[s, a] - r));
            }
        }

        Assert.True(maxChange > 0.1, $"The potential barely changes the rewards ({maxChange}); the test would be vacuous.");

        var q = ValueIteration((s, a) => Step(s, a).Reward);
        var qShaped = ValueIteration((s, a) => shaped[s, a]);
        var phi = potential.Evaluate(obs, priv);

        bool sawLeft = false, sawRight = false;
        for (int s = 1; s < States - 1; s++)
        {
            int best = q[s, 1] > q[s, 0] ? 1 : 0;
            int bestShaped = qShaped[s, 1] > qShaped[s, 0] ? 1 : 0;
            Assert.Equal(best, bestShaped);
            sawLeft |= best == 0;
            sawRight |= best == 1;

            // Ng et al., Theorem 1: Q'(s, a) = Q(s, a) - Phi(s).
            for (int a = 0; a < 2; a++)
                Assert.Equal(q[s, a] - phi.GetFlat(s), qShaped[s, a], 8);
        }

        Assert.True(sawLeft && sawRight, "The optimal policy should use both actions.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Terminal_next_state_has_zero_potential_and_vector_overload_matches_batch()
    {
        var teacher = new PrivilegedResidualValueTeacherModel<double>(1, 1, seed: 41);
        var shaper = new PotentialBasedRewardShaper<double>(new TeacherValuePotential<double>(teacher), 0.9);
        double phiS = teacher.GetObservableLogits(Obs(2)).GetFlat(0);

        double terminal = shaper.ShapeTransition(1.0, new Vector<double>(new[] { 2 / 7.0 }), new Vector<double>(new[] { 3 / 7.0 }), done: true);
        Assert.Equal(1.0 - phiS, terminal, 10);

        double phiNext = teacher.GetObservableLogits(Obs(3)).GetFlat(0);
        double step = shaper.ShapeTransition(1.0, new Vector<double>(new[] { 2 / 7.0 }), new Vector<double>(new[] { 3 / 7.0 }), done: false);
        Assert.Equal(1.0 + 0.9 * phiNext - phiS, step, 10);

        Assert.Throws<ArgumentOutOfRangeException>(() => new PotentialBasedRewardShaper<double>(new TeacherValuePotential<double>(teacher), 1.5));
        Assert.Throws<ArgumentException>(() => new TeacherValuePotential<double>(new PrivilegedResidualTeacherModel<double>(1, 1, 2)));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Terminal_row_ignores_a_non_finite_next_state_potential()
    {
        // Phi is the first feature: Phi(s) = 0.5, and the terminal next state carries NaN.
        var shaper = new PotentialBasedRewardShaper<double>(new FirstFeaturePotential(), 0.9);
        var rewards = new Tensor<double>(new[] { 1.0, 1.0 }, new[] { 2 });
        var states = new Tensor<double>(new[] { 0.5, 0.5 }, new[] { 2, 1 });
        var next = new Tensor<double>(new[] { double.NaN, 2.0 }, new[] { 2, 1 });
        var dones = new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 2 });

        var shaped = shaper.Shape(rewards, states, next, dones);

        Assert.Equal(1.0 - 0.5, shaped.GetFlat(0), 12);
        Assert.Equal(1.0 + 0.9 * 2.0 - 0.5, shaped.GetFlat(1), 12);
    }

    private sealed class FirstFeaturePotential : IStatePotential<double>
    {
        public Tensor<double> Evaluate(Tensor<double> observations, Tensor<double>? privileged = null)
        {
            int rows = observations.Shape[0];
            var values = new double[rows];
            for (int i = 0; i < rows; i++) values[i] = observations[i, 0];
            return new Tensor<double>(values, new[] { rows });
        }
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(-1.0)]
    [InlineData(0.5)]
    [InlineData(2.0)]
    [InlineData(double.NaN)]
    public void Done_flags_other_than_zero_or_one_are_rejected(double flag)
    {
        var teacher = new PrivilegedResidualValueTeacherModel<double>(1, 1, seed: 41);
        var shaper = new PotentialBasedRewardShaper<double>(new TeacherValuePotential<double>(teacher), 0.9);
        var one = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        var obs = new Tensor<double>(new[] { 0.5 }, new[] { 1, 1 });
        Assert.Throws<ArgumentException>(() => shaper.Shape(one, obs, obs, new Tensor<double>(new[] { flag }, new[] { 1 })));
        shaper.Shape(one, obs, obs, new Tensor<double>(new[] { 1.0 }, new[] { 1 }));
        shaper.Shape(one, obs, obs, new Tensor<double>(new[] { 0.0 }, new[] { 1 }));
    }
}
