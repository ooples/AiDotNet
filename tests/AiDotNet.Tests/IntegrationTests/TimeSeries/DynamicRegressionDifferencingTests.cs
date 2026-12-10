using System;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Dynamic regression with ARIMA(p, d, q) errors differences the series and the regressors together before the
/// regression, as R's <c>forecast::Arima(y, xreg = x, order = c(p, d, q))</c> does (Hyndman and Athanasopoulos,
/// Forecasting: Principles and Practice, section 10.1): <c>(1-B)^d y_t = beta (1-B)^d x_t + eta_t</c>, eta ARMA(p, q).
/// Training with d &gt;= 1 used to throw "columns must equal vector length", because the series was differenced
/// (n - d values) and the regressor matrix was not (n rows).
/// </summary>
public class DynamicRegressionDifferencingTests
{
    private const int TrainLength = 160;
    private const int Horizon = 12;
    private const double TrueBeta = 3.0;

    /// <summary>
    /// y_t = 3 x_t + n_t with n_t an ARIMA(1, d, 0) error (AR coefficient 0.5, deterministic pseudo-random shocks of
    /// standard deviation 0.05), plus a constant 5 when d = 0.
    /// </summary>
    private static (Matrix<double> X, Vector<double> Y) Series(int d, int length)
    {
        var x = new Matrix<double>(length, 1);
        var y = new Vector<double>(length);
        var random = new Random(20261210 + d);
        double ar = 0.0;
        double level1 = 0.0;
        double level2 = 0.0;
        for (int t = 0; t < length; t++)
        {
            double shock = 0.05 * (random.NextDouble() * 2.0 - 1.0) * Math.Sqrt(3.0);
            ar = 0.5 * ar + shock;
            double error = ar;
            if (d >= 1)
            {
                level1 += ar;
                error = level1;
            }

            if (d >= 2)
            {
                level2 += level1;
                error = level2;
            }

            double regressor = 10.0 * Math.Sin(t / 5.0) + 0.2 * t;
            x[t, 0] = regressor;
            y[t] = (d == 0 ? 5.0 : 0.0) + TrueBeta * regressor + error;
        }

        return (x, y);
    }

    /// <summary>Least-squares slope of the d-times-differenced y on the d-times-differenced x, the reference beta.</summary>
    private static double DifferencedSlope(Matrix<double> x, Vector<double> y, int d)
    {
        int n = y.Length;
        var dx = new double[n];
        var dy = new double[n];
        for (int t = 0; t < n; t++)
        {
            dx[t] = x[t, 0];
            dy[t] = y[t];
        }

        int length = n;
        for (int k = 0; k < d; k++)
        {
            for (int t = 0; t < length - 1; t++)
            {
                dx[t] = dx[t + 1] - dx[t];
                dy[t] = dy[t + 1] - dy[t];
            }

            length--;
        }

        double meanX = 0.0;
        double meanY = 0.0;
        if (d == 0)
        {
            for (int t = 0; t < length; t++)
            {
                meanX += dx[t];
                meanY += dy[t];
            }

            meanX /= length;
            meanY /= length;
        }

        double sxy = 0.0;
        double sxx = 0.0;
        for (int t = 0; t < length; t++)
        {
            sxy += (dx[t] - meanX) * (dy[t] - meanY);
            sxx += (dx[t] - meanX) * (dx[t] - meanX);
        }

        return sxy / sxx;
    }

    private static DynamicRegressionWithARIMAErrors<double> Model(int d) => new(
        new DynamicRegressionWithARIMAErrorsOptions<double> { AROrder = 1, DifferenceOrder = d, MAOrder = 1 });

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void Trains_and_fits_the_regression_on_the_differenced_series_and_regressors(int d)
    {
        var (x, y) = Series(d, TrainLength);
        var model = Model(d);

        model.Train(x, y);

        var info = model.GetModelMetadata().AdditionalInfo;
        var beta = Assert.IsType<Vector<double>>(info["RegressionCoefficients"]);
        double intercept = Assert.IsType<double>(info["Intercept"]);
        Assert.Equal(1, beta.Length);
        Assert.Equal(DifferencedSlope(x, y, d), beta[0], 6);
        Assert.InRange(beta[0], TrueBeta - 0.05, TrueBeta + 0.05);
        if (d > 0)
        {
            // R's Arima fits a mean only when d = 0: differencing removes any constant.
            Assert.Equal(0.0, intercept);
        }
        else
        {
            Assert.InRange(intercept, 4.5, 5.5);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void Forecasts_past_the_training_data_on_the_level_of_the_series(int d)
    {
        var (allX, allY) = Series(d, TrainLength + Horizon);
        var trainX = allX.GetSubMatrix(0, 0, TrainLength, 1);
        var trainY = allY.GetSubVector(0, TrainLength);
        var futureX = allX.GetSubMatrix(TrainLength, 0, Horizon, 1);
        var model = Model(d);
        model.Train(trainX, trainY);

        var forecast = model.ForecastWithExogenous(futureX);

        Assert.Equal(Horizon, forecast.Length);
        // The shocks are small, so the forecast tracks the held-out values; a level or slope lost in the integration
        // (or a regression on undifferenced regressors) misses by the size of the series.
        for (int h = 0; h < Horizon; h++)
        {
            Assert.True(Math.Abs(forecast[h] - allY[TrainLength + h]) < 0.5 + 0.1 * h * d,
                $"d={d} h={h}: forecast {forecast[h]} vs actual {allY[TrainLength + h]}");
        }

        // Predict over the training rows and the future rows returns the observed values, then the same forecast.
        var predicted = model.Predict(allX);
        Assert.Equal(TrainLength + Horizon, predicted.Length);
        for (int t = 0; t < TrainLength; t++)
        {
            Assert.Equal(trainY[t], predicted[t]);
        }

        for (int h = 0; h < Horizon; h++)
        {
            Assert.Equal(forecast[h], predicted[TrainLength + h], 10);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void Forecast_from_a_new_history_continues_that_history(int d)
    {
        var (allX, allY) = Series(d, TrainLength + Horizon);
        var trainX = allX.GetSubMatrix(0, 0, TrainLength, 1);
        var trainY = allY.GetSubVector(0, TrainLength);
        var model = Model(d);
        model.Train(trainX, trainY);

        // Forecasting from the training data itself is the training-end forecast.
        var futureX = allX.GetSubMatrix(TrainLength, 0, Horizon, 1);
        var fromHistory = model.Forecast(trainY, trainX, futureX);
        var fromTraining = model.ForecastWithExogenous(futureX);
        for (int h = 0; h < Horizon; h++)
        {
            Assert.Equal(fromTraining[h], fromHistory[h], 10);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void A_regularized_fit_forecasts_from_the_errors_and_mean_of_its_final_coefficients(int d)
    {
        var (allX, allY) = Series(d, TrainLength + Horizon);
        var trainX = allX.GetSubMatrix(0, 0, TrainLength, 1);
        var trainY = allY.GetSubVector(0, TrainLength);
        var futureX = allX.GetSubMatrix(TrainLength, 0, Horizon, 1);
        var model = new DynamicRegressionWithARIMAErrors<double>(new DynamicRegressionWithARIMAErrorsOptions<double>
        {
            AROrder = 1,
            DifferenceOrder = d,
            MAOrder = 1,
            Regularization = new AiDotNet.Regularization.L2Regularization<double, Matrix<double>, Vector<double>>(
                new AiDotNet.Models.RegularizationOptions { Strength = 0.2, L1Ratio = 0.0 }),
        });
        model.Train(trainX, trainY);

        var info = model.GetModelMetadata().AdditionalInfo;
        var beta = Assert.IsType<Vector<double>>(info["RegressionCoefficients"]);
        double intercept = Assert.IsType<double>(info["Intercept"]);
        // The regularizer has to bind, or the test cannot tell the final slopes from the OLS ones.
        Assert.True(Math.Abs(beta[0] - DifferencedSlope(trainX, trainY, d)) > 1e-3, $"slope {beta[0]} was not shrunk");
        if (d == 0)
        {
            // The mean is the least-squares one for the shrunk slope, not the one for the OLS slope.
            double meanResidual = 0.0;
            for (int t = 0; t < TrainLength; t++) meanResidual += trainY[t] - intercept - beta[0] * trainX[t, 0];
            Assert.Equal(0.0, meanResidual / TrainLength, 9);
        }

        // The training-end forecast seeds its error recursion from the same errors a forecast from the training data
        // recomputes with the final coefficients.
        var fromHistory = model.Forecast(trainY, trainX, futureX);
        var fromTraining = model.ForecastWithExogenous(futureX);
        for (int h = 0; h < Horizon; h++)
        {
            Assert.Equal(fromHistory[h], fromTraining[h], 10);
        }
    }
}
