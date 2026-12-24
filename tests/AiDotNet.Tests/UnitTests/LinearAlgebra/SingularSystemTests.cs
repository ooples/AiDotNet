using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.CausalInference;
using AiDotNet.GaussianProcesses;
using AiDotNet.Helpers;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.ReinforcementLearning;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.LinearAlgebra;

/// <summary>
/// Singular systems. AiDotNet.Tensors 0.156.0 answers them with NaN and 0.157.0 with an exception; the models give the
/// least-squares solution of smallest norm with either.
/// </summary>
public class SingularSystemTests
{
    private static Tensor<T> Of<T>(int[] shape, params double[] values)
        => new(Array.ConvertAll(values, MathHelper.GetNumericOperations<T>().FromDouble), shape);

    private static void Close<T>(double[] expected, Tensor<T> actual, double tolerance)
    {
        double[] values = Array.ConvertAll(actual.ToArray(), MathHelper.GetNumericOperations<T>().ToDouble);
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], values[i], tolerance);
    }

    private static void HasTheSolutionOfSmallestNorm<T>(double tolerance)
    {
        // The expected values are those of numpy.linalg.lstsq.
        int[] square = { 2, 2 }, column = { 2, 1 };
        Close(new[] { 1.0, 1.0 }, LinalgDispatch<T>.SolveOrMinimumNorm(Of<T>(square, 1, 1, 1, 1), Of<T>(column, 2, 2)), tolerance);
        Close(new[] { 0.4, 0.2 }, LinalgDispatch<T>.SolveOrMinimumNorm(Of<T>(square, 4, 2, 2, 1), Of<T>(column, 2, 1)), tolerance);
        Close(new[] { 1.0, 1.0 }, LinalgDispatch<T>.SolveOrMinimumNorm(Of<T>(square, 1, 1, 0, 0), Of<T>(column, 2, 5)), tolerance);
        Close(new[] { 0.0, 0.0 }, LinalgDispatch<T>.SolveOrMinimumNorm(Of<T>(square, 0, 0, 0, 0), Of<T>(column, 2, 5)), tolerance);
        Close(new[] { 0.8, 1.4 }, LinalgDispatch<T>.SolveOrMinimumNorm(Of<T>(square, 2, 1, 1, 3), Of<T>(column, 3, 5)), tolerance);

        // Two right-hand sides, and a batch in which only the second matrix is singular.
        Close(new[] { 1.0, 0.5, 1.0, 0.5 }, LinalgDispatch<T>.SolveOrMinimumNorm(Of<T>(square, 1, 1, 1, 1), Of<T>(square, 2, 1, 2, 1)), tolerance);
        Close(new[] { 1.0, 2.0, 1.0, 1.0 },
            LinalgDispatch<T>.SolveOrMinimumNorm(Of<T>(new[] { 2, 2, 2 }, 2, 0, 0, 4, 1, 1, 1, 1), Of<T>(new[] { 2, 2, 1 }, 2, 8, 2, 2)), tolerance);
        Close(new[] { 0.16, 0.08, 0.08, 0.04 }, LinalgDispatch<T>.InverseOrPseudoinverse(Of<T>(square, 4, 2, 2, 1)), tolerance);
    }

    [Fact]
    public void A_singular_system_has_the_solution_of_smallest_norm()
    {
        HasTheSolutionOfSmallestNorm<double>(1e-14);
        HasTheSolutionOfSmallestNorm<float>(1e-6);
        HasTheSolutionOfSmallestNorm<decimal>(1e-14);
    }

    [Fact]
    public void Input_that_is_not_finite_does_not_become_a_finite_result()
    {
        double[] result = LinalgDispatch<double>.SolveOrMinimumNorm(
            Of<double>(new[] { 2, 2 }, 0, 0, 0, double.NaN), Of<double>(new[] { 2, 1 }, 1, 1)).ToArray();
        Assert.Contains(result, value => double.IsNaN(value) || double.IsInfinity(value));
    }

    private static void SharesTheWeight<T>(double effectTolerance)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        const int n = 40;
        var x = new Matrix<T>(n, 2);
        var line = new Vector<T>(n);
        var treatment = new Vector<T>(n);
        var outcome = new Vector<T>(n);
        for (int i = 0; i < n; i++)
        {
            double value = 100 + 1.25 * i;
            x[i, 0] = x[i, 1] = ops.FromDouble(value);
            line[i] = ops.FromDouble(4 * value + 1);
            treatment[i] = ops.FromDouble(i % 2);
            outcome[i] = ops.FromDouble(i % 2 == 1 ? 3 + 2 * value : 1 + value);
        }

        // Only the 1e-6 ridge fixes the split between the columns, so rounding shows there: 1e-16 * 1e7 / 1e-6.
        const double tolerance = 1e-3;
        LinearMean<T> mean = LinearMean<T>.FromData(x, line);
        Assert.Equal(2.0, ops.ToDouble(mean.Weights[0]), tolerance);
        Assert.Equal(2.0, ops.ToDouble(mean.Weights[1]), tolerance);
        Assert.Equal(1.0, ops.ToDouble(mean.Bias), tolerance);

        // Without a penalty: ordinary least squares in each group, and the effect is 2 + value.
        var learner = new TLearner<T>(lambda: 0.0);
        learner.Fit(x, treatment, outcome);
        Vector<T> effect = learner.EstimateTreatmentEffect(x);
        for (int i = 0; i < n; i++) Assert.Equal(2 + ops.ToDouble(x[i, 0]), ops.ToDouble(effect[i]), effectTolerance);
    }

    [Fact]
    public void Identical_columns_share_the_weight()
    {
        SharesTheWeight<double>(1e-9);
        SharesTheWeight<float>(1e-2);
    }

    [Fact]
    public void Single_precision_keeps_the_ridge_of_the_feature_selectors()
    {
        const int n = 40;
        double[] values = Enumerable.Range(0, n).Select(i => 100 + 1.25 * i).ToArray();
        var design = Of<float>(new[] { n, 2 }, values.SelectMany(value => new[] { value, value }).ToArray());
        var y = Of<float>(new[] { n }, values.Select(value => 4 * value).ToArray());
        Close(new[] { 2.0, 2.0 }, SubsetRegressionOps.RidgeCoefficients(design, y, 1e-6), 1e-3);
    }

    [Fact]
    public void Identical_support_examples_share_the_dual_weight()
    {
        // Two equal examples of one class: K M is 1 for both. The regularization is rounded away in single precision.
        var (dual, inverse) = ConvexBaseLearners<float>.SolveRidgeDual(
            Of<float>(new[] { 2, 2 }, 4, 4, 4, 4), Of<float>(new[] { 2, 2 }, 1, 0, 1, 0), 1e-8);
        Close(new[] { 0.125, 0.0, 0.125, 0.0 }, dual, 1e-6);
        Close(new[] { 0.0625, 0.0625, 0.0625, 0.0625 }, inverse, 1e-6);
    }

    [Fact]
    public void Policy_evaluation_without_regularization_accepts_identical_features()
    {
        var state = new Vector<double>(new[] { 1.0, 1.0 });
        var samples = Enumerable.Range(0, 3).Select(_ => (state, 0, 2.0, state, true)).ToList();
        Matrix<double> weights = RLTensorOps.Lstdq(samples, (s, _) => s, _ => 0, 0.9, 0.0, 1, 2);
        Assert.Equal(1.0, weights[0, 0], 1e-12);
        Assert.Equal(1.0, weights[0, 1], 1e-12);
    }

    [Fact]
    public void Neighbours_on_a_line_need_a_regularization()
    {
        // Two neighbours in one dimension: every pair of weights on a line fits, so scikit-learn refuses this too.
        var x = Of<double>(new[] { 3, 1 }, 0, 1, 2);
        int[] neighbours = { 1, 2, 0, 2, 0, 1 };
        var error = Assert.Throws<InvalidOperationException>(() => FeatureSelectionTensorOps.BarycenterWeights(x, neighbours, 2, 0.0));
        Assert.Contains("regularization", error.Message);
        Assert.All(FeatureSelectionTensorOps.BarycenterWeights(x, neighbours, 2, 1e-3).ToArray(), value => Assert.False(double.IsNaN(value)));
    }

    private static readonly Lazy<JsonElement> Reference = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "LinearAlgebra", "ReferenceData", "singular_systems.json"))).RootElement);

    private static double[] Numbers(JsonElement parent, string name)
        => parent.GetProperty(name).EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static void MatchesLinearRegression<T>(double tolerance)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (JsonElement test in Reference.Value.GetProperty("learners").EnumerateArray())
        {
            int rows = test.GetProperty("rows").GetInt32(), columns = test.GetProperty("columns").GetInt32();
            Matrix<T> x = Of<T>(new[] { rows, columns }, Numbers(test, "x")).ToMatrix();
            Vector<T> treatment = Of<T>(new[] { rows }, Numbers(test, "treatment")).ToVector();
            Vector<T> y = Of<T>(new[] { rows }, Numbers(test, "y")).ToVector();
            double[] expected = Numbers(test, "tLearner");
            Matrix<T> points = Of<T>(new[] { expected.Length, columns }, Numbers(test, "new")).ToMatrix();

            var separate = new TLearner<T>(lambda: 0.0);
            separate.Fit(x, treatment, y);
            Vector<T> effect = separate.EstimateTreatmentEffect(points);
            var single = new SLearner<T>(lambda: 0.0);
            single.Fit(x, treatment, y);
            Vector<T> shared = single.EstimateTreatmentEffect(points);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.Equal(expected[i], ops.ToDouble(effect[i]), tolerance);
                Assert.Equal(test.GetProperty("sLearner").GetDouble(), ops.ToDouble(shared[i]), tolerance);
            }
        }
    }

    [Fact]
    public void Learners_without_a_penalty_match_LinearRegression_of_scikit_learn()
    {
        MatchesLinearRegression<double>(1e-10);
        MatchesLinearRegression<float>(1e-4);
    }

    [Fact]
    public void Policy_evaluation_without_regularization_matches_lstsq_of_numpy()
    {
        JsonElement test = Reference.Value.GetProperty("policy");
        double[] states = Numbers(test, "states"), next = Numbers(test, "next"), rewards = Numbers(test, "rewards"), expected = Numbers(test, "weights");
        bool[] done = test.GetProperty("done").EnumerateArray().Select(value => value.GetBoolean()).ToArray();
        Vector<double> Row(double[] values, int row) => new(values.Skip(3 * row).Take(3).ToArray());
        var samples = Enumerable.Range(0, rewards.Length).Select(i => (Row(states, i), 0, rewards[i], Row(next, i), done[i])).ToList();

        Matrix<double> weights = RLTensorOps.Lstdq(samples, (state, _) => state, _ => 0, test.GetProperty("gamma").GetDouble(), 0.0, 1, 3);
        for (int i = 0; i < 3; i++) Assert.Equal(expected[i], weights[0, i], 1e-10);
    }
}
