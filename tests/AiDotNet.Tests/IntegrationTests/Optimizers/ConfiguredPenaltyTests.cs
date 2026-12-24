using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// A penalty has the same effect whether it is set on the builder or on the optimizer's options, and it counts once.
/// Proximal gradient descent kept its own copy, so the builder's penalty never reached its step, and it added the penalty
/// to the gradient as well.
/// </summary>
public class ConfiguredPenaltyTests
{
    private const int Rows = 40;
    private const double Rate = 0.1;

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(Rows, 3);
        var y = new Vector<double>(Rows);
        for (int row = 0; row < Rows; row++)
        {
            for (int column = 0; column < 3; column++) x[row, column] = Math.Sin((row + 1) * (column + 1) * 0.7);
            y[row] = 0.5 + x[row, 0] - (0.6 * x[row, 1]) + (0.3 * x[row, 2]);
        }

        return (x, y);
    }

    private static IRegularization<double, Matrix<double>, Vector<double>> Penalty(string kind) => kind switch
    {
        "none" => new NoRegularization<double, Matrix<double>, Vector<double>>(),
        "L1" => new L1Regularization<double, Matrix<double>, Vector<double>>(
            new RegularizationOptions { Type = RegularizationType.L1, Strength = 0.004, L1Ratio = 1.0 }),
        _ => new L2Regularization<double, Matrix<double>, Vector<double>>(
            new RegularizationOptions { Type = RegularizationType.L2, Strength = 0.03, L1Ratio = 0.0 }),
    };

    private static GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>> Optimizer(
        bool proximal, IFullModel<double, Matrix<double>, Vector<double>> model, int epochs, string? penalty)
    {
        GradientBasedOptimizerOptions<double, Matrix<double>, Vector<double>> options = proximal
            ? new ProximalGradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>> { BatchSize = Rows }
            : new GradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>> { BatchSize = Rows };
        options.InitialLearningRate = Rate;
        options.MaxIterations = epochs;
        options.Seed = 3;
        options.UseAdaptiveLearningRate = false;
        options.UseEarlyStopping = false;
        options.EnableGradientClipping = false;
        if (penalty is not null) options.Regularization = Penalty(penalty);
        return options is ProximalGradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>> ista
            ? new ProximalGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(model, ista)
            : new GradientDescentOptimizer<double, Matrix<double>, Vector<double>>(
                model, (GradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>>)options);
    }

    private static async Task<double[]> BuildAsync(bool proximal, string? onOptions, string? onBuilder)
    {
        var (x, y) = Data();
        var model = new LinearVectorModel(3);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Optimizer(proximal, model, epochs: 5, onOptions))
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y));
        if (onBuilder is not null) builder.ConfigureRegularization(Penalty(onBuilder));
        return (await builder.BuildAsync()).Predict(x).ToArray();
    }

    [Theory(Timeout = 120000)]
    [InlineData(true, "L1")]
    [InlineData(true, "L2")]
    [InlineData(true, "none")]
    [InlineData(false, "L1")]
    [InlineData(false, "L2")]
    [InlineData(false, "none")]
    public async Task TheBuildersPenalty_TrainsLikeTheSameOneOnTheOptions(bool proximal, string penalty)
    {
        double[] expected = await BuildAsync(proximal, onOptions: penalty, onBuilder: null);
        double[] actual = await BuildAsync(proximal, onOptions: null, onBuilder: penalty);
        double[] other = await BuildAsync(proximal, onOptions: null, onBuilder: penalty == "none" ? "L2" : "none");

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
        Assert.True(expected.Zip(other, (a, b) => Math.Abs(a - b)).Max() > 1e-6, "The penalty has no effect.");
    }

    private static double[] OneStep(bool proximal, string penalty)
    {
        var (x, y) = Data();
        var optimizer = Optimizer(proximal, new LinearVectorModel(3), epochs: 1, penalty);
        var result = optimizer.Optimize(new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        });
        return Assert.IsAssignableFrom<IParameterizable<double, Matrix<double>, Vector<double>>>(result.BestSolution)
            .GetParameters().ToArray();
    }

    /// <summary>
    /// One full-batch step against its definition. Proximal gradient descent: the plain step, then the penalty's proximal
    /// operator. Gradient descent: the penalty's gradient at the starting weights, times the rate.
    /// </summary>
    [Theory]
    [InlineData(true, "L1")]
    [InlineData(true, "L2")]
    [InlineData(false, "L1")]
    [InlineData(false, "L2")]
    public void OneStep_AppliesThePenaltyOnce(bool proximal, string penalty)
    {
        double[] start = new LinearVectorModel(3).GetParameters().ToArray();
        double[] plain = OneStep(proximal, "none");
        double[] stepped = OneStep(proximal, penalty);
        double strength = Penalty(penalty).GetOptions().Strength;

        Assert.Equal(plain.Length, stepped.Length);
        for (int i = 0; i < plain.Length; i++)
        {
            double expected = (proximal, penalty) switch
            {
                (true, "L1") => Math.Sign(plain[i]) * Math.Max(0.0, Math.Abs(plain[i]) - strength),
                (true, _) => plain[i] * (1.0 - strength),
                (false, "L1") => plain[i] - (Rate * strength * Math.Sign(start[i])),
                _ => plain[i] - (Rate * strength * start[i]),
            };
            Assert.Equal(expected, stepped[i], 12);
        }
    }
}
