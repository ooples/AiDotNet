using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

public class RegressionFeatureCountGuardTests
{
    private static (Matrix<double> X, Vector<double> Y, Matrix<double> WrongCols) CreateRegressionData()
    {
        var x = new Matrix<double>(12, 3);
        var y = new Vector<double>(12);
        for (int i = 0; i < 12; i++)
        {
            x[i, 0] = i + 1.0;
            x[i, 1] = (i % 4) + 0.5;
            x[i, 2] = (i * 0.25) + 1.0;
            y[i] = 2.0 * x[i, 0] - 1.5 * x[i, 1] + 0.5 * x[i, 2] + 3.0;
        }

        var wrongCols = new Matrix<double>(2, 2);
        wrongCols[0, 0] = 1.0;
        wrongCols[0, 1] = 2.0;
        wrongCols[1, 0] = 3.0;
        wrongCols[1, 1] = 4.0;

        return (x, y, wrongCols);
    }

    [Fact]
    public void HistGradientBoostingRegression_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, y, wrongCols) = CreateRegressionData();
        var model = new HistGradientBoostingRegression<double>();
        model.Train(x, y);

        var validPreds = model.Predict(x);
        Assert.Equal(x.Rows, validPreds.Length);

        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void PartialLeastSquaresRegression_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, y, wrongCols) = CreateRegressionData();
        var model = new PartialLeastSquaresRegression<double>(new PartialLeastSquaresRegressionOptions<double>
        {
            NumComponents = 2
        });
        model.Train(x, y);

        var validPreds = model.Predict(x);
        Assert.Equal(x.Rows, validPreds.Length);

        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void QuantileRegression_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, y, wrongCols) = CreateRegressionData();
        var model = new QuantileRegression<double>(new QuantileRegressionOptions<double>
        {
            Quantile = 0.5
        });
        model.Train(x, y);

        var validPreds = model.Predict(x);
        Assert.Equal(x.Rows, validPreds.Length);

        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void MultivariateRegression_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, y, wrongCols) = CreateRegressionData();
        var model = new MultivariateRegression<double>();
        model.Train(x, y);

        var validPreds = model.Predict(x);
        Assert.Equal(x.Rows, validPreds.Length);

        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void SupportVectorRegression_LegacyOls_RequiresExactFeatureCount()
    {
        // New fits always use the kernel path. Recreate the stored fields of a pre-kernel model.
        var model = new SupportVectorRegression<double>();
        const System.Reflection.BindingFlags fields = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
        var type = model.GetType();
        type.GetField("_olsCoefficients", fields)!.SetValue(model, new Vector<double>(new[] { 2.0, -3.0 }));
        type.GetField("_olsIntercept", fields)!.SetValue(model, 1.0);
        type.GetField("_useOLS", fields)!.SetValue(model, true);

        var input = new Matrix<double>(1, 2);
        input[0, 0] = 4;
        input[0, 1] = 2;
        Assert.Equal(3.0, model.Predict(input)[0]);
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(1, 1)));
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(1, 3)));
    }

    [Fact]
    public void SupportVectorRegression_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, y, wrongCols) = CreateRegressionData();
        var model = new SupportVectorRegression<double>();
        model.Train(x, y);

        var validPreds = model.Predict(x);
        Assert.Equal(x.Rows, validPreds.Length);

        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void MultilayerPerceptronRegression_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, y, wrongCols) = CreateRegressionData();
        var model = new MultilayerPerceptronRegression<double>();
        model.Train(x, y);

        var validPreds = model.Predict(x);
        Assert.Equal(x.Rows, validPreds.Length);

        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void NeuralNetworkRegression_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, y, wrongCols) = CreateRegressionData();
        var model = new NeuralNetworkRegression<double>();
        model.Train(x, y);

        var validPreds = model.Predict(x);
        Assert.Equal(x.Rows, validPreds.Length);

        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }
}
