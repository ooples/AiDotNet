using System;
using System.Linq;
using System.Threading.Tasks;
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

    /// <summary>
    /// The generalised-least-squares slope of the d-times-differenced y on the d-times-differenced x (with a mean when
    /// d = 0) under the ARMA(1, 1) error covariance at (phi, theta): what the exact likelihood's slope is at the fitted
    /// error model. It is computed here from the errors' autocovariances, not by the Kalman filter the model uses.
    /// </summary>
    private static double DifferencedGlsSlope(Matrix<double> x, Vector<double> y, int d, double phi, double theta)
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

        // ARMA(1, 1) autocovariances (unit innovation variance): gamma0, gamma1, then gamma_k = phi gamma_{k-1}.
        var gamma = new double[length];
        gamma[0] = (1.0 + 2.0 * phi * theta + theta * theta) / (1.0 - phi * phi);
        if (length > 1) gamma[1] = (1.0 + phi * theta) * (phi + theta) / (1.0 - phi * phi);
        for (int k = 2; k < length; k++) gamma[k] = phi * gamma[k - 1];

        // Cholesky of the Toeplitz covariance, then whiten the columns and the target.
        var l = new double[length, length];
        for (int i = 0; i < length; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = gamma[i - j];
                for (int k = 0; k < j; k++) sum -= l[i, k] * l[j, k];
                l[i, j] = i == j ? Math.Sqrt(sum) : sum / l[j, j];
            }
        }

        double[] Whiten(double[] v)
        {
            var z = new double[length];
            for (int i = 0; i < length; i++)
            {
                double sum = v[i];
                for (int k = 0; k < i; k++) sum -= l[i, k] * z[k];
                z[i] = sum / l[i, i];
            }

            return z;
        }

        var ones = new double[length];
        for (int t = 0; t < length; t++) ones[t] = 1.0;
        double[] wx = Whiten(dx.Take(length).ToArray());
        double[] wy = Whiten(dy.Take(length).ToArray());
        if (d > 0)
        {
            return wx.Zip(wy, (a, b) => a * b).Sum() / wx.Sum(a => a * a);
        }

        // With a mean: the slope of the two-column GLS regression on [1, x].
        double[] w1 = Whiten(ones);
        double s11 = w1.Sum(a => a * a), s1x = w1.Zip(wx, (a, b) => a * b).Sum(), sxx = wx.Sum(a => a * a);
        double s1y = w1.Zip(wy, (a, b) => a * b).Sum(), sxy = wx.Zip(wy, (a, b) => a * b).Sum();
        return (s11 * sxy - s1x * s1y) / (s11 * sxx - s1x * s1x);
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
        // The slope is fitted with the errors by exact maximum likelihood, so it is the GLS slope at the fitted error
        // model (least squares, which this was compared with before, ignores the errors' correlation).
        double phi = Assert.IsType<Vector<double>>(info["ARCoefficients"])[0];
        double theta = Assert.IsType<Vector<double>>(info["MACoefficients"])[0];
        Assert.Equal(DifferencedGlsSlope(x, y, d, phi, theta), beta[0], 6);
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

        if (d == 0)
        {
            return;
        }

        // A history that differs from the training data: the same series raised by a constant. Differencing removes the
        // constant, so the regression errors are unchanged and only the integration level moves; every forecast moves by
        // the constant. A forecast that ignored the history it was given would not move.
        const double shift = 250.0;
        var shiftedY = trainY.Clone();
        for (int t = 0; t < shiftedY.Length; t++) shiftedY[t] += shift;
        var fromShifted = model.Forecast(shiftedY, trainX, futureX);
        for (int h = 0; h < Horizon; h++)
        {
            Assert.Equal(fromHistory[h] + shift, fromShifted[h], 8);
        }
    }

    [Fact]
    public void A_constant_regressor_gets_a_zero_slope_and_the_mean_fit_still_trains()
    {
        // The constant column duplicates the intercept: centring it gives a zero column and a singular normal matrix.
        var x = new Matrix<double>(new double[,] { { 1 }, { 1 }, { 1 }, { 1 } });
        var y = new Vector<double>(new[] { 1.0, 2.0, 4.0, 5.0 });
        var model = Model(0);

        model.Train(x, y);

        var info = model.GetModelMetadata().AdditionalInfo;
        var beta = Assert.IsType<Vector<double>>(info["RegressionCoefficients"]);
        Assert.Equal(0.0, beta[0]);
        Assert.Equal(3.0, Assert.IsType<double>(info["Intercept"]), 12);
        var forecast = model.ForecastWithExogenous(new Matrix<double>(new double[,] { { 1 }, { 1 } }));
        Assert.All(forecast, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"forecast {v} is not finite"));
    }

    [Fact]
    public void A_constant_regressor_beside_a_varying_one_keeps_the_varying_slope()
    {
        var x = new Matrix<double>(6, 2);
        var y = new Vector<double>(6);
        double[] noise = { 0.1, -0.2, 0.05, 0.15, -0.1, 0.0 };
        for (int t = 0; t < 6; t++)
        {
            x[t, 0] = 2.0;
            x[t, 1] = t * t;
            y[t] = 4.0 + 1.5 * x[t, 1] + noise[t];
        }

        var model = Model(0);
        model.Train(x, y);

        var beta = Assert.IsType<Vector<double>>(model.GetModelMetadata().AdditionalInfo["RegressionCoefficients"]);
        Assert.Equal(0.0, beta[0]);
        Assert.InRange(beta[1], 1.45, 1.55);
    }

    [Theory]
    [InlineData(0, new[] { 0.0, 1.0, 2.0, 3.0 }, new[] { 7.0, 7.0, 7.0, 7.0 }, new[] { 4.0, 5.0 }, new[] { 7.0, 7.0 })]
    [InlineData(1, new[] { 0.0, 1.0, 3.0, 6.0 }, new[] { 0.0, 0.0, 0.0, 0.0 }, new[] { 10.0, 15.0 }, new[] { 0.0, 0.0 })]
    public void Residuals_without_variation_train_to_the_regression_forecast(
        int d, double[] xs, double[] ys, double[] futureXs, double[] expected)
    {
        var x = new Matrix<double>(xs.Length, 1);
        for (int t = 0; t < xs.Length; t++) x[t, 0] = xs[t];
        var future = new Matrix<double>(futureXs.Length, 1);
        for (int t = 0; t < futureXs.Length; t++) future[t, 0] = futureXs[t];
        var model = Model(d);

        model.Train(x, new Vector<double>(ys));

        var forecast = model.ForecastWithExogenous(future);
        for (int h = 0; h < expected.Length; h++)
        {
            Assert.Equal(expected[h], forecast[h], 10);
        }
    }

    [Fact(Timeout = 30000)]
    public async Task A_difference_order_too_large_for_the_series_is_rejected_before_training()
    {
        var x = new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 3 } });
        var y = new Vector<double>(new[] { 1.0, 2.0, 3.0, 5.0 });
        var model = new DynamicRegressionWithARIMAErrors<double>(new DynamicRegressionWithARIMAErrorsOptions<double>
        {
            AROrder = 1,
            MAOrder = 1,
            DifferenceOrder = int.MaxValue,
        });

        await Task.Run(() => Assert.Throws<ArgumentException>(() => model.Train(x, y)));
    }

    [Fact]
    public void A_fit_that_throws_part_way_cannot_be_forecast_from_until_a_fit_completes()
    {
        var (allX, allY) = Series(0, TrainLength + Horizon);
        var trainX = allX.GetSubMatrix(0, 0, TrainLength, 1);
        var trainY = allY.GetSubVector(0, TrainLength);
        var futureX = allX.GetSubMatrix(TrainLength, 0, Horizon, 1);
        var regularizer = new FailsOnceRegularization();
        var model = new DynamicRegressionWithARIMAErrors<double>(new DynamicRegressionWithARIMAErrorsOptions<double>
        {
            AROrder = 1,
            DifferenceOrder = 0,
            MAOrder = 1,
            Regularization = regularizer,
        });

        Assert.ThrowsAny<Exception>(() => model.Train(trainX, trainY));
        Assert.Throws<InvalidOperationException>(() => model.ForecastWithExogenous(futureX));
        Assert.Throws<InvalidOperationException>(() => model.Forecast(trainY, trainX, futureX));

        model.Train(trainX, trainY);
        Assert.Equal(Horizon, model.ForecastWithExogenous(futureX).Length);
    }

    [Fact]
    public void Forecasts_use_the_fitted_difference_order_not_a_later_options_change()
    {
        var (allX, allY) = Series(1, TrainLength + Horizon);
        var trainX = allX.GetSubMatrix(0, 0, TrainLength, 1);
        var trainY = allY.GetSubVector(0, TrainLength);
        var futureX = allX.GetSubMatrix(TrainLength, 0, Horizon, 1);
        var options = new DynamicRegressionWithARIMAErrorsOptions<double> { AROrder = 1, DifferenceOrder = 1, MAOrder = 1 };
        var model = new DynamicRegressionWithARIMAErrors<double>(options);
        model.Train(trainX, trainY);
        var before = model.ForecastWithExogenous(futureX);
        var beforeFromHistory = model.Forecast(trainY, trainX, futureX);

        options.DifferenceOrder = 0;

        var after = model.ForecastWithExogenous(futureX);
        var afterFromHistory = model.Forecast(trainY, trainX, futureX);
        for (int h = 0; h < Horizon; h++)
        {
            Assert.Equal(before[h], after[h], 12);
            Assert.Equal(beforeFromHistory[h], afterFromHistory[h], 12);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void A_saved_and_loaded_model_keeps_its_regression_slope(int d)
    {
        var (allX, allY) = Series(d, TrainLength + Horizon);
        var trainX = allX.GetSubMatrix(0, 0, TrainLength, 1);
        var trainY = allY.GetSubVector(0, TrainLength);
        var futureX = allX.GetSubMatrix(TrainLength, 0, Horizon, 1);
        var model = Model(d);
        model.Train(trainX, trainY);

        var loaded = Model(d);
        loaded.Deserialize(model.Serialize());

        var beta = Assert.IsType<Vector<double>>(loaded.GetModelMetadata().AdditionalInfo["RegressionCoefficients"]);
        Assert.InRange(beta[0], TrueBeta - 0.05, TrueBeta + 0.05);
        var expectedPredict = model.Predict(allX);
        var actualPredict = loaded.Predict(allX);
        var expectedForecast = model.Forecast(trainY, trainX, futureX);
        var actualForecast = loaded.Forecast(trainY, trainX, futureX);
        for (int t = 0; t < expectedPredict.Length; t++)
        {
            Assert.Equal(expectedPredict[t], actualPredict[t], 10);
        }

        for (int h = 0; h < Horizon; h++)
        {
            Assert.Equal(expectedForecast[h], actualForecast[h], 10);
        }
    }

    /// <summary>A regularizer that throws the first time it shrinks the slopes, then leaves them unchanged.</summary>
    private sealed class FailsOnceRegularization : AiDotNet.Regularization.NoRegularization<double, Matrix<double>, Vector<double>>
    {
        private bool _failed;

        public override Vector<double> Regularize(Vector<double> data)
        {
            if (!_failed)
            {
                _failed = true;
                throw new InvalidOperationException("regularizer failure");
            }

            return base.Regularize(data);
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
