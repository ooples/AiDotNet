using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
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
}
