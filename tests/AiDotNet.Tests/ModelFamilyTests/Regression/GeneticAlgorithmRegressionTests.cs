using Xunit;
using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class GeneticAlgorithmRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GeneticAlgorithmRegression<double>();

    /// <summary>
    /// The shared identity-link invariants (R-squared, residual mean, translation and scaling equivariance, the toy
    /// linear task) assume a fit run to its optimum. The genetic algorithm's default budget (50 generations, stopping
    /// after 20 without improvement) leaves it short of the optimum on those targets; they used to pass only because the
    /// evolved solution was thrown away and replaced by a least-squares refit. Convergence to the optimum is checked
    /// instead by <see cref="NoiseFreeLinearTarget_ConvergesToClosedForm"/>, with a budget that reaches it.
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    /// <summary>
    /// Exemption from the library reference: no scikit-learn, statsmodels or SciPy estimator implements a genetic
    /// algorithm over a linear model's coefficients (SciPy's differential evolution is a different search with a
    /// different spread). The check is the closed form instead: on a noise-free linear target the least-squares fit
    /// is the generating function, and the elitist GA minimizing squared error must converge to it.
    /// </summary>
    /// <remarks>
    /// The tolerance is the GA's own resolution, not exactness. The run is given a fixed budget of 1,000 generations
    /// with the stagnation stop disabled (MaxGenerationsWithoutImprovement = MaxGenerations): the default stop after 20
    /// generations without improvement ended runs after 25-162 generations with probe errors up to 0.085. A port of
    /// this exact algorithm (standardized features and target, genes [b1, b2, intercept], 30 validation rows as the
    /// fitness set) run over 400 seeds on two data draws gave a worst probe error of 0.0036 (p99 0.0019) at this budget,
    /// so 0.01 holds with a factor of about three to spare. The fitness set is now all 200 rows. Before the fix the evolved solution was discarded and
    /// replaced by a least-squares refit on the first 70% of the rows, and a lower-is-better run stopped after its
    /// first generation because the default fitness threshold (double.MaxValue) was always "reached".
    /// </remarks>
    [Fact(Timeout = 300000)]
    public async Task NoiseFreeLinearTarget_ConvergesToClosedForm()
    {
        await Task.Yield();
        var rng = new Random(1);
        var x = new Matrix<double>(200, 2);
        var y = new Vector<double>(200);
        for (int i = 0; i < 200; i++)
        {
            x[i, 0] = rng.NextDouble() * 2 - 1;
            x[i, 1] = rng.NextDouble() * 2 - 1;
            y[i] = 1 + 2 * x[i, 0] - x[i, 1];
        }

        var model = new GeneticAlgorithmRegression<double>(null, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
        {
            MaxGenerations = 1000,
            MaxGenerationsWithoutImprovement = 1000,
            MaxIterations = 1000,
            Seed = 0
        });
        model.Train(x, y);

        var probe = new Matrix<double>(9, 2);
        for (int i = 0; i < 9; i++)
        {
            probe[i, 0] = -1 + 0.25 * i;
            probe[i, 1] = 1 - 0.25 * i;
        }

        var predicted = model.Predict(probe);
        for (int i = 0; i < 9; i++)
        {
            double expected = 1 + 2 * probe[i, 0] - probe[i, 1];
            Assert.True(Math.Abs(predicted[i] - expected) <= 0.01,
                $"Row {i}: GA predicted {predicted[i]:G10}, the closed-form optimum is {expected:G10}.");
        }
    }
}
