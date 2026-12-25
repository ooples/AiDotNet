using System;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML;

/// <summary>A search candidate does not hold an entry per pair of training rows when its method does not need that.</summary>
public class LargeTableMemoryTests
{
    /// <summary>A large kernel matrix is built in blocks, which must not change what is refused.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(2100)] // More entries than one block holds.
    public void KernelMatrix_RefusesRowsOfDifferentLengths(int rows)
    {
        var left = new Matrix<double>(rows, 2);
        var right = new Matrix<double>(rows, 3);
        var options = new NonLinearRegressionOptions();

        var error = Assert.Throws<System.ArgumentException>(() => RegressionEngineOps2.KernelMatrix(left, right, options));
        Assert.Equal("right", error.ParamName);

        var empty = RegressionEngineOps2.KernelMatrix(new Matrix<double>(0, 2), right, options);
        Assert.Equal((0, rows), (empty.Rows, empty.Columns));
    }

    [Fact(Timeout = 300_000)]
    public async System.Threading.Tasks.Task SupportVectors_LearnFromMoreRowsThanTheKernelMatrixIsBuiltFor()
    {
        await System.Threading.Tasks.Task.Yield();
        const int rows = 6000; // The whole kernel matrix is built up to 5120 rows of doubles (200 MB).
        var (x, y) = Curve(rows);
        var model = new SupportVectorRegression<double>(new SupportVectorRegressionOptions { C = 10 });

        model.Train(x, y);

        AssertFits(model, x, y, within: 0.2);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void KernelModels_DoNotKeepTheKernelMatrix(bool ridge)
    {
        const int rows = 300;
        var (x, y) = Curve(rows);
        IFullModel<double, Matrix<double>, Vector<double>> model =
            ridge ? new KernelRidgeRegression<double>() : new GaussianProcessRegression<double>();

        model.Train(x, y);
        var predictions = model.Predict(x);
        byte[] saved = model.Serialize();

        Assert.True(saved.Length < rows * rows * sizeof(double) / 2,
            $"The saved model takes {saved.Length} bytes; the kernel matrix alone would take {rows * rows * sizeof(double)}.");
        IFullModel<double, Matrix<double>, Vector<double>> loaded =
            ridge ? new KernelRidgeRegression<double>() : new GaussianProcessRegression<double>();
        loaded.Deserialize(saved);
        var again = loaded.Predict(x);
        for (int i = 0; i < rows; i++) Assert.Equal(predictions[i], again[i], 12);
    }

    [Fact(Timeout = 300_000)]
    public async System.Threading.Tasks.Task RobustRegression_WeighsManyRowsWithoutADiagonalMatrix()
    {
        await System.Threading.Tasks.Task.Yield();
        const int rows = 20_000; // A diagonal matrix of the weights would take 3.2 GB.
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = Math.Sin(i);
            y[i] = 1.0 + (2.0 * x[i, 0]) + (0.01 * Math.Sin(3.0 * i)) + (i % 50 == 0 ? 100.0 : 0.0);
        }

        var model = new RobustRegression<double>();
        model.Train(x, y);

        var line = model.Predict(new Matrix<double>(new double[,] { { 0.0 }, { 1.0 } }));
        Assert.InRange(line[0], 0.95, 1.05);
        Assert.InRange(line[1], 2.95, 3.05);
    }

    private static (Matrix<double> X, Vector<double> Y) Curve(int rows)
    {
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = 4.0 * i / rows;
            y[i] = Math.Sin(2.0 * x[i, 0]);
        }

        return (x, y);
    }

    private static void AssertFits(
        IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, Vector<double> y, double within)
    {
        var predicted = model.Predict(x);
        for (int i = 0; i < y.Length; i++) Assert.InRange(predicted[i], y[i] - within, y[i] + within);
    }
}
