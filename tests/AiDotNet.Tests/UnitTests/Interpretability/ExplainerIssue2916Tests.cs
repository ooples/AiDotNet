using AiDotNet.Interpretability.Explainers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Interpretability;

/// <summary>
/// Issue #2916: KernelSHAP (exact efficiency constraint, true kernel weights, consistent background), TreeSHAP
/// (Lundberg et al. 2018 Algorithm 2), LIME (sampling around the instance) and the counterfactual search (both step
/// directions), each checked against its reference definition.
/// </summary>
public class ExplainerIssue2916Tests
{
    private static Func<Matrix<double>, Vector<double>> Linear(double[] w, double bias = 1.0) => m =>
        new Vector<double>(Enumerable.Range(0, m.Rows).Select(i => bias + Enumerable.Range(0, w.Length).Sum(j => w[j] * m[i, j])).ToArray());

    private static Matrix<double> Background(int rows, int columns, int seed)
    {
        var random = new Random(seed);
        var data = new double[rows, columns];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++)
                data[i, j] = random.NextDouble() * 4 - 2;
        return new Matrix<double>(data);
    }

    private static double ColumnMean(Matrix<double> m, int j) => Enumerable.Range(0, m.Rows).Average(i => m[i, j]);

    [Fact]
    public void KernelShap_LinearModel_IsExactlyWeightTimesCenteredValue()
    {
        var w = new[] { 3.0, -2.0, 0.5, 1.0 };
        var background = Background(8, 4, 0);
        var x = new Vector<double>(new[] { 1.0, 2.0, -1.0, 0.5 });

        var phi = new SHAPExplainer<double>(Linear(w), background, nSamples: 500, randomState: 0).Explain(x).ShapValues;

        for (int j = 0; j < 4; j++)
            Assert.Equal(w[j] * (x[j] - ColumnMean(background, j)), phi[j], 9);
    }

    [Fact]
    public void KernelShap_SampledCoalitions_ManyBackgroundRows_StayExactForLinearModel()
    {
        // 2^6 - 2 = 62 coalitions exceed the 40-sample budget, so coalitions are sampled; the 25 background rows are
        // all used both for the baseline and for the masked predictions.
        var w = new[] { 3.0, -2.0, 0.5, 1.0, -1.5, 2.5 };
        var background = Background(25, 6, 1);
        var x = new Vector<double>(new[] { 1.0, 2.0, -1.0, 0.5, 1.5, -0.5 });

        var explanation = new SHAPExplainer<double>(Linear(w), background, nSamples: 40, randomState: 3).Explain(x);

        for (int j = 0; j < 6; j++)
            Assert.Equal(w[j] * (x[j] - ColumnMean(background, j)), explanation.ShapValues[j], 8);
        Assert.Equal(explanation.Prediction - explanation.BaselineValue, explanation.ShapValues.Sum(), 9);
    }

    [Fact]
    public void KernelShap_SingleSample_UsesANonTrivialCoalitionInsteadOfAnEqualSplit()
    {
        // f(x) = x0 with a zero background: one non-trivial coalition already identifies phi = (1, 0). An empty or
        // full draw used to leave no evidence and return the fabricated equal split (0.5, 0.5).
        Func<Matrix<double>, Vector<double>> f = m => new Vector<double>(Enumerable.Range(0, m.Rows).Select(i => m[i, 0]).ToArray());
        var background = new Matrix<double>(new double[1, 2]);

        for (int seed = 0; seed < 8; seed++)
        {
            var phi = new SHAPExplainer<double>(f, background, nSamples: 1, randomState: seed)
                .Explain(new Vector<double>(new[] { 1.0, 1.0 })).ShapValues;
            Assert.Equal(1.0, phi[0], 12);
            Assert.Equal(0.0, phi[1], 12);
        }
    }

    [Fact]
    public void KernelShap_ManyFeatures_TinyKernelWeights_AreFiniteAndExact()
    {
        // With 20 features the Shapley kernel weights are ~1e-6, far below an absolute pivot cutoff; the solve must be
        // scale-relative and still return the exact linear attributions.
        var w = Enumerable.Range(0, 20).Select(j => (j % 5) - 2.0 + 0.25 * j).ToArray();
        var background = Background(4, 20, 2);
        var x = new Vector<double>(Enumerable.Range(0, 20).Select(j => 0.1 * j - 1.0).ToArray());

        var phi = new SHAPExplainer<double>(Linear(w), background, nSamples: 3000, randomState: 5).Explain(x).ShapValues;

        for (int j = 0; j < 20; j++)
            Assert.Equal(w[j] * (x[j] - ColumnMean(background, j)), phi[j], 6);
    }

    [Fact]
    public void KernelShap_TooFewSamplesToIdentifyEveryFeature_StaysFiniteAndEfficient()
    {
        // Three features and a single sampled coalition leave a direction the samples never constrain: the
        // minimum-norm solution is finite and the attributions still sum to f(x) - E[f].
        var w = new[] { 1.0, 2.0, 3.0 };
        var background = Background(5, 3, 4);
        var explanation = new SHAPExplainer<double>(Linear(w), background, nSamples: 1, randomState: 0)
            .Explain(new Vector<double>(new[] { 1.0, -1.0, 0.5 }));

        Assert.All(explanation.ShapValues.ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.Equal(explanation.Prediction - explanation.BaselineValue, explanation.ShapValues.Sum(), 9);
    }

    private static DecisionTreeNode<double> Leaf(double value) => new(value);

    private static DecisionTreeNode<double> Split(int feature, double threshold, int left, int right,
        DecisionTreeNode<double> l, DecisionTreeNode<double> r) =>
        new(feature, threshold) { LeftSampleCount = left, RightSampleCount = right, Left = l, Right = r };

    [Fact]
    public void TreeShap_ZeroCoverBranchSplittingAgainOnAPathFeature_GivesNoNaN()
    {
        // All training cover goes left at the root, so the right branch (which splits on x0 again) has zero cover.
        // E[f] = 0.5 * 1 + 0.5 * 3 = 2 and f(-1, 1) = 3; knowing x0 changes nothing, so phi = (0, 1).
        var tree = Split(0, 0.0, 10, 0,
            Split(1, 0.0, 5, 5, Leaf(1.0), Leaf(3.0)),
            Split(0, 1.0, 0, 0, Leaf(100.0), Leaf(200.0)));

        var phi = new TreeSHAPExplainer<double>(tree, 2, 2.0).Explain(new Vector<double>(new[] { -1.0, 1.0 })).ShapValues;

        Assert.Equal(0.0, phi[0], 12);
        Assert.Equal(1.0, phi[1], 12);
    }

    [Fact]
    public void TreeShap_Stump_GivesHalfToTheSplitFeature()
    {
        var stump = Split(0, 0.0, 50, 50, Leaf(0.0), Leaf(1.0));

        var phi = new TreeSHAPExplainer<double>(stump, 2, 0.5).Explain(new Vector<double>(new[] { 1.0, 0.0 })).ShapValues;

        Assert.Equal(0.5, phi[0], 12);
        Assert.Equal(0.0, phi[1], 12);
    }

    /// <summary>A depth-3 tree that splits on feature 0 three times, with consistent covers.</summary>
    private static DecisionTreeNode<double> DeepTree() =>
        Split(0, 0.0, 60, 40,
            Split(1, 0.5, 35, 25,
                Split(0, -1.0, 15, 20, Leaf(1.0), Leaf(2.0)),
                Leaf(3.5)),
            Split(2, 0.0, 10, 30,
                Leaf(-1.0),
                Split(0, 1.0, 12, 18, Leaf(4.0), Leaf(6.0))));

    /// <summary>The path-dependent conditional expectation TreeSHAP explains: features in S follow x, the others
    /// are averaged by cover.</summary>
    private static double Expect(DecisionTreeNode<double> node, double[] x, ISet<int> known)
    {
        if (node.IsLeaf) return node.Prediction;
        var left = node.Left ?? throw new InvalidOperationException();
        var right = node.Right ?? throw new InvalidOperationException();
        if (known.Contains(node.FeatureIndex))
            return Expect(x[node.FeatureIndex] <= node.SplitValue ? left : right, x, known);
        double total = node.LeftSampleCount + node.RightSampleCount;
        return (node.LeftSampleCount * Expect(left, x, known) + node.RightSampleCount * Expect(right, x, known)) / total;
    }

    private static double[] BruteForceShapley(DecisionTreeNode<double> tree, double[] x)
    {
        int m = x.Length;
        var phi = new double[m];
        double Factorial(int k) => Enumerable.Range(1, k).Aggregate(1.0, (a, b) => a * b);
        for (int i = 0; i < m; i++)
        {
            for (int mask = 0; mask < 1 << m; mask++)
            {
                if ((mask >> i & 1) == 1) continue;
                var s = new HashSet<int>(Enumerable.Range(0, m).Where(j => (mask >> j & 1) == 1));
                double weight = Factorial(s.Count) * Factorial(m - s.Count - 1) / Factorial(m);
                var withI = new HashSet<int>(s) { i };
                phi[i] += weight * (Expect(tree, x, withI) - Expect(tree, x, s));
            }
        }

        return phi;
    }

    [Theory]
    [InlineData(1.5, 1.0, -0.5)]
    [InlineData(-1.5, 0.3, 1.0)]
    [InlineData(0.7, -1.5, 0.2)]
    [InlineData(-0.5, 0.9, 0.0)]
    [InlineData(1.2, 0.0, 0.5)]
    public void TreeShap_RepeatedSplitFeature_MatchesExactShapleyAndAddsUp(double x0, double x1, double x2)
    {
        var tree = DeepTree();
        var x = new[] { x0, x1, x2 };
        double expected = Expect(tree, x, new HashSet<int>());

        var explanation = new TreeSHAPExplainer<double>(tree, 3, expected).Explain(new Vector<double>(x));
        var reference = BruteForceShapley(tree, x);

        for (int j = 0; j < 3; j++)
            Assert.Equal(reference[j], explanation.ShapValues[j], 10);
        Assert.Equal(explanation.Prediction - expected, explanation.ShapValues.Sum(), 10);
    }

    [Fact]
    public void Lime_LinearModel_RecoversTheWeightsWithPerfectLocalFit()
    {
        var w = new[] { 3.0, -2.0, 0.5, 1.0 };
        var result = new LIMEExplainer<double>(Linear(w), 4, nSamples: 5000, randomState: 0)
            .Explain(new Vector<double>(new[] { 1.0, 2.0, -1.0, 0.5 }));

        // With unit feature scales a coefficient is the effect of a one standard deviation change: the weight.
        for (int j = 0; j < 4; j++)
            Assert.Equal(w[j], result.Coefficients[j], 4);
        Assert.True(result.LocalR2 > 0.9999, $"local R^2 = {result.LocalR2}");
    }

    [Fact]
    public void Lime_FeatureScales_ScaleTheCoefficients()
    {
        var w = new[] { 3.0, -2.0 };
        var result = new LIMEExplainer<double>(Linear(w), 2, nSamples: 2000, featureStdDevs: new[] { 2.0, 0.5 }, randomState: 1)
            .Explain(new Vector<double>(new[] { 0.3, -0.7 }));

        Assert.Equal(6.0, result.Coefficients[0], 4);
        Assert.Equal(-1.0, result.Coefficients[1], 4);
    }

    [Fact]
    public void Lime_FirstSampleIsTheInstanceExactly_ForDecimal()
    {
        // The perturbations are drawn in double, but row 0 must be the instance itself: 10000000000000000.1m does not
        // survive a double round trip.
        const decimal value = 10000000000000000.1m;
        decimal? firstRow = null;
        Func<Matrix<decimal>, Vector<decimal>> g = m =>
        {
            if (m.Rows > 1 && firstRow is null) firstRow = m[0, 0];
            return new Vector<decimal>(Enumerable.Range(0, m.Rows).Select(i => m[i, 0] - 10000000000000000m).ToArray());
        };

        new LIMEExplainer<decimal>(g, 1, nSamples: 10, randomState: 0).Explain(new Vector<decimal>(new[] { value }));

        Assert.Equal(value, firstRow);
    }

    [Fact]
    public void Counterfactual_FeatureWithNegativeEffect_IsDecreased()
    {
        // p = sigmoid(-2 x0): at x = (1, 0), p = 0.119, and the prediction crosses 0.5 only when x0 < 0.
        Func<Matrix<double>, Vector<double>> g = m =>
            new Vector<double>(Enumerable.Range(0, m.Rows).Select(i => 1 / (1 + Math.Exp(2 * m[i, 0]))).ToArray());

        var cf = new CounterfactualExplainer<double>(g, 2, maxIterations: 1000, stepSize: 0.1, randomState: 0)
            .Explain(new Vector<double>(new[] { 1.0, 0.0 }));

        var input = cf.CounterfactualInput ?? throw new InvalidOperationException("no counterfactual input");
        var prediction = cf.CounterfactualPrediction ?? throw new InvalidOperationException("no counterfactual prediction");
        Assert.True(input[0] < 0, $"x0 = {input[0]}");
        Assert.True(prediction[0] >= 0.5, $"prediction {prediction[0]} did not cross the threshold");
        Assert.True(cf.FeatureChanges.ContainsKey(0));
        Assert.True(cf.IsValid);
    }

    [Fact]
    public void Counterfactual_StopsAtTheFirstCoordinateThatReachesTheTarget()
    {
        // p = sigmoid(-2 (x0 + x1)) at (0.05, 0.05) is 0.45; one step down on either feature crosses 0.5, so the
        // counterfactual changes a single feature even when two may change.
        Func<Matrix<double>, Vector<double>> g = m =>
            new Vector<double>(Enumerable.Range(0, m.Rows).Select(i => 1 / (1 + Math.Exp(2 * (m[i, 0] + m[i, 1])))).ToArray());

        var cf = new CounterfactualExplainer<double>(g, 2, maxIterations: 100, stepSize: 0.1, maxChanges: 2, randomState: 0)
            .Explain(new Vector<double>(new[] { 0.05, 0.05 }));

        Assert.True(cf.IsValid);
        Assert.Single(cf.FeatureChanges);
    }

    [Fact]
    public void Counterfactual_UnreachableTarget_ReturnsClosestAttemptMarkedInvalid()
    {
        // p = 0.4 * sigmoid(x0) never reaches 0.5, so no counterfactual exists. The explainer returns its closest
        // attempt (a higher prediction than the original's) and marks it invalid, as DiCE/alibi report validity.
        Func<Matrix<double>, Vector<double>> g = m =>
            new Vector<double>(Enumerable.Range(0, m.Rows).Select(i => 0.4 / (1 + Math.Exp(-m[i, 0]))).ToArray());

        var cf = new CounterfactualExplainer<double>(g, 2, maxIterations: 50, stepSize: 0.1, randomState: 0)
            .Explain(new Vector<double>(new[] { 0.0, 0.0 }));

        Assert.False(cf.IsValid);
        var prediction = cf.CounterfactualPrediction ?? throw new InvalidOperationException("no counterfactual prediction");
        Assert.True(prediction[0] < 0.5, $"prediction {prediction[0]}");
        Assert.True(prediction[0] > 0.2, $"closest attempt {prediction[0]} made no progress from 0.2");
    }
}
