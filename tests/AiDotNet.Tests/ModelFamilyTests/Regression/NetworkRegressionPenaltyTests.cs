using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.Algorithms;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// The regularization given to a network regression has to change what it learns. Without a hidden layer the network
/// is a linear model with one feature of unit variance, so its optimum is known: the loss gradient 2(w - w0) plus the
/// penalty's gradient is zero.
/// </summary>
public class NetworkRegressionPenaltyTests
{
    private const int Rows = 16;

    private static double Slope(bool perceptron, IRegularization<double, Matrix<double>, Vector<double>>? regularization)
    {
        var x = new Matrix<double>(Rows, 1);
        var y = new Vector<double>(Rows);
        double mean = 0, squares = 0;
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = Math.Sin(0.7 + 1.3 * i);
            mean += x[i, 0] / Rows;
        }

        // Unit variance, so a model that standardizes its features and one that does not solve the same problem.
        for (int i = 0; i < Rows; i++) squares += (x[i, 0] - mean) * (x[i, 0] - mean) / Rows;
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = (x[i, 0] - mean) / Math.Sqrt(squares);
            y[i] = 3.0 * x[i, 0] + 5.0;
        }

        IFullModel<double, Matrix<double>, Vector<double>> model = perceptron
            ? new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 1, 1 }, MaxEpochs = 6000, BatchSize = Rows, LearningRate = 0.002, Tolerance = 0.0,
            }, regularization)
            : new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 1, 1 }, Epochs = 6000, BatchSize = Rows, LearningRate = 0.002,
            }, regularization);
        model.Train(x, y);

        var probe = new Matrix<double>(2, 1);
        probe[1, 0] = 1.0;
        var predicted = model.Predict(probe);
        return predicted[1] - predicted[0];
    }

    private static RegularizationOptions Strength(double strength, double l1Ratio)
        => new() { Strength = strength, L1Ratio = l1Ratio };

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task L2_ShrinksTheWeightToTheRidgeSolution(bool perceptron)
    {
        await System.Threading.Tasks.Task.Yield();
        double plain = Slope(perceptron, null);
        Assert.Equal(3.0, plain, 3);

        double ridge = Slope(perceptron,
            new L2Regularization<double, Matrix<double>, Vector<double>>(Strength(0.5, 0.0)));
        Assert.Equal(3.0 * 2.0 / 2.5, ridge, 3);
    }

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task L1_ShrinksTheWeightInProportionToItsStrength(bool perceptron)
    {
        await System.Threading.Tasks.Task.Yield();
        double Shrink(double strength) => 3.0 - Slope(perceptron,
            new L1Regularization<double, Matrix<double>, Vector<double>>(Strength(strength, 1.0)));

        double small = Shrink(0.4);
        Assert.InRange(small, 0.5, 0.7);
        Assert.Equal(2.0 * small, Shrink(0.8), 2);
    }
    /// <summary>
    /// AiModelResult.FineTune and Adapt call Train again and again, so a second call must go on from the trained weights
    /// instead of starting a new network.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task TrainingAgain_GoesOnFromTheTrainedWeights(bool perceptron)
    {
        await System.Threading.Tasks.Task.Yield();
        var x = new Matrix<double>(32, 1);
        var y = new Vector<double>(32);
        for (int i = 0; i < 32; i++)
        {
            x[i, 0] = (i - 15.5) / 10.0;
            y[i] = 3.0 * x[i, 0] + 5.0;
        }

        IFullModel<double, Matrix<double>, Vector<double>> model = perceptron
            ? new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 1, 1 }, MaxEpochs = 5, BatchSize = 32, LearningRate = 0.01, Tolerance = 0.0, Seed = 1,
            })
            : new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 1, 1 }, Epochs = 5, BatchSize = 32, LearningRate = 0.01, Seed = 1,
            });

        double Error()
        {
            var predicted = model.Predict(x);
            return Enumerable.Range(0, 32).Average(i => Math.Pow(predicted[i] - y[i], 2));
        }

        model.Train(x, y);
        double once = Error();
        for (int call = 0; call < 100; call++) model.Train(x, y);
        Assert.True(Error() < 0.1 * once, $"mean squared error {once} after one call, {Error()} after 101");
    }
    /// <summary>
    /// Fine-tuning, adapting and transferring a trained network start from what it has learned: one more call leaves its
    /// error near the one before, far from the error of a new network after one call.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData(true, "fine-tune")]
    [InlineData(false, "fine-tune")]
    [InlineData(true, "adapt")]
    [InlineData(false, "adapt")]
    [InlineData(true, "transfer")]
    [InlineData(false, "transfer")]
    public async System.Threading.Tasks.Task FineTuningAndTransfer_StartFromTheLearnedWeights(bool perceptron, string way)
    {
        await System.Threading.Tasks.Task.Yield();
        double[] slopes = { 3.0, -2.0, 1.0, -4.0 };
        var random = new Random(7);
        var x = new Matrix<double>(64, slopes.Length);
        var y = new Vector<double>(64);
        for (int i = 0; i < 64; i++)
        {
            y[i] = 5.0;
            for (int f = 0; f < slopes.Length; f++)
            {
                x[i, f] = (2.0 * random.NextDouble()) - 1.0;
                y[i] += slopes[f] * x[i, f];
            }
        }

        IFullModel<double, Matrix<double>, Vector<double>> Create() => perceptron
            ? new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 4, 1 }, MaxEpochs = 5, BatchSize = 64, LearningRate = 0.01, Tolerance = 0.0, Seed = 1,
            })
            : new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 4, 1 }, Epochs = 5, BatchSize = 64, LearningRate = 0.01, Seed = 1,
            });

        double Error(IFullModel<double, Matrix<double>, Vector<double>> model)
        {
            var predicted = model.Predict(x);
            return Enumerable.Range(0, 64).Average(i => Math.Pow(predicted[i] - y[i], 2));
        }

        var fresh = Create();
        fresh.Train(x, y);
        double newNetwork = Error(fresh);

        var trained = Create();
        for (int call = 0; call < 200; call++) trained.Train(x, y);
        double before = Error(trained);
        Assert.True(before < 0.1 * newNetwork, $"mean squared error {before} after 200 calls, {newNetwork} after one");

        var result = new AiModelResult<double, Matrix<double>, Vector<double>> { Model = trained };
        if (way == "fine-tune") result.FineTune(x, y, epochs: 1);
        else if (way == "adapt") result.Adapt(x, y, steps: 1);
        else trained = new TransferNeuralNetwork<double>().Transfer(trained, x, x, y);

        double after = Error(trained);
        Assert.True(Math.Abs(after - before) < 0.1 * (newNetwork - before),
            $"mean squared error {before} before, {after} after, {newNetwork} for a new network");
    }
}

/// <summary>A pipeline handed to the model itself applies to the rows it answers as well as to those it learns from.</summary>
public class GeneticAlgorithmRegressionPipelineTests
{
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        // Far from zero, so coefficients of the scaled features are far off on the raw ones.
        var random = new Random(8);
        var x = new Matrix<double>(200, 2);
        var y = new Vector<double>(200);
        for (int i = 0; i < x.Rows; i++)
        {
            x[i, 0] = 100 + (5 * random.NextDouble());
            x[i, 1] = -40 + (20 * random.NextDouble());
            y[i] = 1 + (2 * x[i, 0]) - x[i, 1];
        }

        return (x, y);
    }

    private static GeneticAlgorithmRegression<double> Scaled()
        => new(
            gaOptions: new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MaxGenerations = 300,
                MaxGenerationsWithoutImprovement = 300,
                MaxIterations = 300,
                Seed = 0,
            },
            preprocessingPipeline: new AiDotNet.Preprocessing.PreprocessingPipeline<double, Matrix<double>, Matrix<double>>()
                .Add("scale", new AiDotNet.Preprocessing.Scalers.StandardScaler<double>()));

    private static double R2(Vector<double> y, Vector<double> predicted)
    {
        double mean = y.ToArray().Average(), error = 0, spread = 0;
        for (int i = 0; i < y.Length; i++)
        {
            error += (y[i] - predicted[i]) * (y[i] - predicted[i]);
            spread += (y[i] - mean) * (y[i] - mean);
        }

        return 1 - (error / spread);
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_AnswersRowsAsItLearnedThem()
    {
        var (x, y) = Data();
        var result = await new AiDotNet.AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(Scaled())
            .BuildAsync();

        double r2 = R2(y, result.Predict(x));
        Assert.True(r2 > 0.95, $"R2 = {r2:F4}");
    }

    [Fact(Timeout = 300000)]
    public async Task CopyAndLoadedModel_KeepTheFittedPipeline()
    {
        await Task.Yield();
        var (x, y) = Data();
        var model = Scaled();
        model.Train(x, y);
        double[] expected = model.Predict(x).ToArray();
        var copy = model.Clone();
        var loaded = new GeneticAlgorithmRegression<double>();
        loaded.Deserialize(model.Serialize());

        Assert.Equal(expected, copy.Predict(x).ToArray());
        Assert.Equal(expected, loaded.Predict(x).ToArray());

        // Training the copy on other rows leaves the first model's pipeline alone.
        var shifted = x.Clone();
        for (int i = 0; i < x.Rows; i++) shifted[i, 0] += 1000;
        copy.Train(shifted, y);
        Assert.Equal(expected, model.Predict(x).ToArray());
    }
}
