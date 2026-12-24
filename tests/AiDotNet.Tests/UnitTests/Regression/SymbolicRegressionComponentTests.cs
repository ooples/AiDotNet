using System;
using System.Linq;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>Regression tests for issue #3013 items 4 (SymbolicRegression) and 5 (RAkEL labelsets).</summary>
public class SymbolicRegressionComponentTests
{
    [Theory]
    [Trait("category", "unit")]
    // gplearn.functions._protected_division([1, 1, 1, 3], [0, 0.0005, 0.5, -0.002]) = [1, 1, 2, -1500].
    [InlineData(1.0, 0.0, 1.0)]
    [InlineData(1.0, 0.0005, 1.0)]
    [InlineData(1.0, 0.5, 2.0)]
    [InlineData(3.0, -0.002, -1500.0)]
    public void Division_is_protected_like_gplearn(double numerator, double denominator, double expected)
    {
        var tree = new ExpressionTree<double, Matrix<double>, Vector<double>>(ExpressionNodeType.Divide);
        tree.SetLeft(new ExpressionTree<double, Matrix<double>, Vector<double>>(ExpressionNodeType.Variable, 0));
        tree.SetRight(new ExpressionTree<double, Matrix<double>, Vector<double>>(ExpressionNodeType.Variable, 1));
        Assert.Equal(expected, tree.Evaluate(new Vector<double>(new[] { numerator, denominator })), 9);
    }

    private static (Matrix<double> X, Vector<double> Y) Data(int n, int seed)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = 4 * random.NextDouble() - 2;
            x[i, 1] = 4 * random.NextDouble() - 2;
            y[i] = x[i, 0] * x[i, 0] + 3 * x[i, 1];
        }

        for (int i = 0; i < 10; i++) y[i] = 1000;
        return (x, y);
    }

    private static SymbolicRegressionOptions Options() => new() { PopulationSize = 60, MaxGenerations = 15, Seed = 1 };

    private sealed class DropFirstRows : IOutlierRemoval<double, Matrix<double>, Vector<double>>
    {
        public int Calls { get; private set; }

        public (Matrix<double> CleanedInputs, Vector<double> CleanedOutputs) RemoveOutliers(Matrix<double> inputs, Vector<double> outputs)
        {
            Calls++;
            int keep = inputs.Rows - 10;
            return (inputs.GetSubMatrix(10, 0, keep, inputs.Columns), outputs.GetSubVector(10, keep));
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Outlier_removal_and_regularization_are_applied()
    {
        var (x, y) = Data(80, 3);
        var plain = new SymbolicRegression<double>(Options());
        plain.Train(x, y);

        var removal = new DropFirstRows();
        var cleaned = new SymbolicRegression<double>(Options(), outlierRemoval: removal);
        cleaned.Train(x, y);
        Assert.Equal(1, removal.Calls);
        Assert.True(plain.Predict(x).ToArray().Zip(cleaned.Predict(x).ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-6);

        var regularized = new SymbolicRegression<double>(Options(),
            regularization: new L2Regularization<double, Matrix<double>, Vector<double>>(new RegularizationOptions { Strength = 0.5 }));
        regularized.Train(x, y);
        Assert.True(plain.Predict(x).ToArray().Zip(regularized.Predict(x).ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Predictions_stay_finite_where_a_denominator_is_zero()
    {
        var (x, y) = Data(120, 5);
        var model = new SymbolicRegression<double>(Options());
        model.Train(x, y);
        var probe = new Matrix<double>(new double[,] { { 1, 0 }, { -1, 0 }, { 0, 0 }, { 0.5, 0.0001 } });
        Assert.All(model.Predict(probe).ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    private static PreprocessingPipeline<double, Matrix<double>, Matrix<double>> Scaling()
        => new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>().Add("scale", new StandardScaler<double>());

    [Fact]
    [Trait("category", "unit")]
    public void Training_a_copy_does_not_refit_the_source_models_pipeline()
    {
        var (x, y) = Data(120, 5);
        var model = new SymbolicRegression<double>(Options(), preprocessingPipeline: Scaling());
        model.Train(x, y);
        var before = model.Predict(x).ToArray();

        // The copy trains on shifted features: with a shared pipeline its centering moved the source's too.
        var shifted = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                shifted[i, j] = x[i, j] + 100;
        var copy = Assert.IsType<SymbolicRegression<double>>(model.Clone());
        copy.Train(shifted, y);

        Assert.Equal(before, model.Predict(x).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void Serialization_round_trip_keeps_the_fitted_pipeline()
    {
        var (x, y) = Data(120, 5);
        var model = new SymbolicRegression<double>(Options(), preprocessingPipeline: Scaling());
        model.Train(x, y);

        var restored = new SymbolicRegression<double>(Options());
        restored.Deserialize(model.Serialize());

        Assert.Equal(model.Predict(x).ToArray(), restored.Predict(x).ToArray());
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(256)]
    [InlineData(259)]
    [InlineData(600)]
    public void Search_computes_every_program_like_the_expression_tree(int rows)
    {
        // The search works on blocks of rows with vector instructions, the tree on one row at a time. The answers must be
        // the same bits for every operator, for constants on either side and on the rows after the last full vector.
        var random = new Random(rows);
        var columns = Enumerable.Range(0, 3).Select(c => Enumerable.Range(0, rows)
            .Select(i => i % 5 == c ? 0.0005 * (c - 1) : 4 * random.NextDouble() - 2).ToArray()).ToArray();
        var x = new Matrix<double>(rows, 3);
        for (int i = 0; i < rows; i++)
            for (int c = 0; c < 3; c++)
                x[i, c] = columns[c][i];

        var evaluator = new SymbolicExpressionSearch.Evaluator(columns, new double[rows], 0.001);
        for (int trial = 0; trial < 200; trial++)
        {
            var program = new System.Collections.Generic.List<SymbolicExpressionSearch.Node>();
            var tree = Grow(random, program, 1 + trial % 8);
            Assert.Equal(program.Count, SymbolicExpressionSearch.SubtreeEnd(program.ToArray(), 0));
            Assert.Equal(tree.Predict(x).ToArray(), evaluator.Values(program.ToArray()));
        }
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(-1.0, 1.0, false)]
    [InlineData(0.5, 2.0, true)]
    [InlineData(-2.0, -0.5, true)]
    public void A_program_with_a_pole_between_the_training_rows_has_the_worst_error(double low, double high, bool usable)
    {
        // 1 / x on rows that miss zero: only the range of x shows that the divisor passes through it.
        var column = new[] { low, 0.6 * low + 0.4 * high, high };
        var evaluator = new SymbolicExpressionSearch.Evaluator(new[] { column }, new[] { 1.0, 5.0, 2.0 }, 0.001);
        var fit = evaluator.Fit(new SymbolicExpressionSearch.Node[]
        {
            new(SymbolicExpressionSearch.Operation.Divide),
            new(SymbolicExpressionSearch.Operation.Constant, 1.0),
            new(SymbolicExpressionSearch.Operation.Variable, 0.0)
        });
        Assert.Equal(usable, !double.IsInfinity(fit.Mse));
    }

    private static ExpressionTree<double, Matrix<double>, Vector<double>> Grow(
        Random random, System.Collections.Generic.List<SymbolicExpressionSearch.Node> program, int depth)
    {
        if (depth == 1)
        {
            bool variable = random.NextDouble() < 0.6;
            double value = variable ? random.Next(3) : random.Next(4) == 0 ? 0.0 : 2 * random.NextDouble() - 1;
            program.Add(new(variable ? SymbolicExpressionSearch.Operation.Variable : SymbolicExpressionSearch.Operation.Constant, value));
            return new(variable ? ExpressionNodeType.Variable : ExpressionNodeType.Constant, value);
        }

        var (operation, type) = random.Next(4) switch
        {
            0 => (SymbolicExpressionSearch.Operation.Add, ExpressionNodeType.Add),
            1 => (SymbolicExpressionSearch.Operation.Subtract, ExpressionNodeType.Subtract),
            2 => (SymbolicExpressionSearch.Operation.Multiply, ExpressionNodeType.Multiply),
            _ => (SymbolicExpressionSearch.Operation.Divide, ExpressionNodeType.Divide)
        };
        program.Add(new(operation));
        var tree = new ExpressionTree<double, Matrix<double>, Vector<double>>(type);
        tree.SetLeft(Grow(random, program, random.Next(3) == 0 ? 1 : depth - 1));
        tree.SetRight(Grow(random, program, random.Next(3) == 0 ? 1 : depth - 1));
        return tree;
    }

    [Fact]
    [Trait("category", "unit")]
    public void Default_search_on_an_ordinary_table_stays_far_below_a_minute()
    {
        // 1,500 rows of 8 columns with noise, so that all 1,000 default generations run. It took over 150 seconds.
        var random = new Random(4);
        var x = new Matrix<double>(1500, 8);
        var y = new Vector<double>(1500);
        for (int i = 0; i < 1500; i++)
        {
            for (int j = 0; j < 8; j++) x[i, j] = 2 * random.NextDouble() - 1;
            y[i] = Math.Sin(3 * x[i, 0]) + x[i, 1] * x[i, 2] + 0.3 * random.NextDouble();
        }

        var model = new SymbolicRegression<double>(new SymbolicRegressionOptions { Seed = 1 });
        var clock = System.Diagnostics.Stopwatch.StartNew();
        model.Train(x, y);
        Assert.True(clock.Elapsed.TotalSeconds < 60, $"training took {clock.Elapsed.TotalSeconds:0.0} s");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Unusable_settings_and_values_are_refused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new SymbolicRegression<double>(new SymbolicRegressionOptions { PopulationSize = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SymbolicRegression<double>(new SymbolicRegressionOptions { MaxGenerations = -1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SymbolicRegression<double>(new SymbolicRegressionOptions { CrossoverRate = 1.5 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SymbolicRegression<double>(new SymbolicRegressionOptions { MutationRate = double.NaN }));

        var (x, y) = Data(30, 5);
        x[3, 1] = double.NaN;
        Assert.Contains("NaN", Assert.Throws<ArgumentException>(() => new SymbolicRegression<double>(Options()).Train(x, y)).Message);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Physics_learner_answers_like_the_expression_it_took_over_and_repeats_itself()
    {
        var random = new Random(2);
        var x = new Matrix<double>(150, 2);
        var y = new Vector<double>(150);
        for (int i = 0; i < 150; i++)
        {
            x[i, 0] = 4 * random.NextDouble() - 2;
            x[i, 1] = 1 + random.NextDouble();
            y[i] = x[i, 0] / x[i, 1];
        }

        var learner = new AiDotNet.PhysicsInformed.ScientificML.SymbolicPhysicsLearner<double>();
        learner.Train(x, y);
        var again = new AiDotNet.PhysicsInformed.ScientificML.SymbolicPhysicsLearner<double>();
        again.Train(x, y);

        // A divisor of zero: symbolic regression answers 1 for such a division, and so must the equation taken from it.
        var probe = new Matrix<double>(new double[,] { { 1, 0 }, { -1, 0 }, { 0, 0 }, { 0.5, 0.0001 } });
        Assert.All(learner.Predict(probe).ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.Equal(learner.Predict(x).ToArray(), again.Predict(x).ToArray());

        var restored = new AiDotNet.PhysicsInformed.ScientificML.SymbolicPhysicsLearner<double>();
        restored.Deserialize(learner.Serialize());
        Assert.Equal(learner.Predict(x).ToArray(), restored.Predict(x).ToArray());
        Assert.Equal(learner.Predict(probe).ToArray(), restored.Predict(probe).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void RAkEL_draws_distinct_labelsets_capped_at_the_number_of_k_subsets()
    {
        var random = new Random(1);
        var features = new Matrix<double>(30, 3);
        var labels = new Matrix<double>(30, 5);
        for (int i = 0; i < 30; i++)
        {
            for (int j = 0; j < 3; j++) features[i, j] = random.NextDouble();
            for (int j = 0; j < 5; j++) labels[i, j] = random.NextDouble() < 0.4 ? 1 : 0;
        }

        var rakel = new RAkELClassifier<double>(labelsetSize: 3, numLabelsets: 10, seed: 1);
        rakel.Train(features, labels);
        Assert.Equal(10, rakel.Labelsets.Select(s => string.Join(",", s)).Distinct().Count());

        // More labelsets than C(5, 3) = 10 are capped at the 10 distinct ones (RAkELo, Tsoumakas et al. 2011).
        var capped = new RAkELClassifier<double>(labelsetSize: 3, numLabelsets: 25, seed: 1);
        capped.Train(features, labels);
        Assert.Equal(10, capped.Labelsets.Count);
        Assert.Equal(10, capped.Labelsets.Select(s => string.Join(",", s)).Distinct().Count());
    }
}
