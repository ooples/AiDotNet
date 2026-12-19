using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Hand-computed answers for the ARIMA part of Zhang's (2003) ARIMA + neural-network hybrid with the network's
/// correction switched off (TrainingEpochs = 0, so no network is fitted and its correction is zero).
/// </summary>
/// <remarks>
/// With d = 1 the ARIMA(1,1,1) forecast is the conditional recursion on w[t] = y[t+1] - y[t]:
/// e[0] = 0, e[t] = w[t] - c - φ w[t-1] - θ e[t-1]; the first forecast is c + φ w[m-1] + θ e[m-1], later ones
/// c + φ w-hat[previous] (future innovations are zero), integrated back by cumulative sums from the last
/// observation. The fitted constant c is private, but it enters every forecast of a history of a given length
/// through the same affine term, so the DIFFERENCE between the forecasts of two equally long histories is the
/// c = 0 recursion applied to them: that is checked exactly, for coefficients set through SetParameters.
/// φ and θ are written at the offsets the model's ParameterLayout gives for _arParameters and _maParameters;
/// the test also reads the coefficients back from GetModelMetadata to confirm they reached the model.
/// Tolerance 1e-10: a few dozen double operations on values of order 10, rounding ~1e-14.
/// </remarks>
public class NeuralNetworkARIMAModelExactAnswerTests
{
    private const double Phi = 0.6;
    private const double Theta = -0.4;
    private const double Tolerance = 1e-10;

    // The offset of a named component in the parameter vector, read from the model's own layout.
    private static int Offset(AiDotNet.TimeSeries.TimeSeriesModelBase<double> model, string field) =>
        checked((int)model.ParameterLayout.Slots.First(s => s.StableId.EndsWith("::" + field, StringComparison.Ordinal)).Offset!.Value);

    private static NeuralNetworkARIMAModel<double> TrainArimaOnly()
    {
        var model = new NeuralNetworkARIMAModel<double>(new NeuralNetworkARIMAOptions<double>
        {
            AROrder = 1,
            MAOrder = 1,
            DifferencingOrder = 1,
            TrainingEpochs = 0,
        });

        const int n = 30;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = t;
            y[t] = 0.5 * t + Math.Sin(t) + 0.3 * Math.Cos(2.7 * t);
        }

        model.Train(x, y);
        return model;
    }

    // The c = 0 ARIMA(1,1,1) conditional forecast, written out by hand.
    private static double[] HandForecast(double[] y, double phi, double theta, int steps)
    {
        int m = y.Length - 1;
        var w = new double[m];
        for (int t = 0; t < m; t++) w[t] = y[t + 1] - y[t];

        var e = new double[m];
        for (int t = 1; t < m; t++) e[t] = w[t] - phi * w[t - 1] - theta * e[t - 1];

        var forecast = new double[steps];
        double previousW = phi * w[m - 1] + theta * e[m - 1];
        double level = y[y.Length - 1] + previousW;
        forecast[0] = level;
        for (int h = 1; h < steps; h++)
        {
            previousW = phi * previousW;
            level += previousW;
            forecast[h] = level;
        }

        return forecast;
    }

    [Fact]
    public void Forecast_ZeroNetwork_DifferenceOfTwoHistoriesMatchesHandArimaRecursion()
    {
        var model = TrainArimaOnly();
        var parameters = model.GetParameters();
        parameters[Offset(model, "_arParameters")] = Phi;
        parameters[Offset(model, "_maParameters")] = Theta;
        model.SetParameters(parameters);

        var info = model.GetModelMetadata().AdditionalInfo;
        Assert.Equal(Phi, ((Vector<double>)info["AR Parameters"])[0], 15);
        Assert.Equal(Theta, ((Vector<double>)info["MA Parameters"])[0], 15);

        double[] first = { 1.0, 2.5, 2.0, 4.0, 3.5, 5.0, 6.5, 6.0 };
        double[] second = { 0.5, 1.0, 3.0, 2.0, 4.5, 4.0, 5.0, 7.5 };
        const int steps = 3;

        var forecastFirst = model.Forecast(new Vector<double>(first), steps);
        var forecastSecond = model.Forecast(new Vector<double>(second), steps);
        double[] handFirst = HandForecast(first, Phi, Theta, steps);
        double[] handSecond = HandForecast(second, Phi, Theta, steps);

        // Worked first step for `first`: w = (1.5, -0.5, 2, -0.5, 1.5, 1.5, -0.5); the innovations run
        // e1 = -1.4, e2 = 1.74, e3 = -1.004, e4 = 1.3984, e5 = 1.15936, e6 = -0.936256, so the first forecast is
        // 6 + 0.6(-0.5) - 0.4(-0.936256) = 6.0745024 (plus the constant's term, which cancels below).
        Assert.Equal(6.0745024, handFirst[0], 12);

        for (int h = 0; h < steps; h++)
        {
            Assert.Equal(handFirst[h] - handSecond[h], forecastFirst[h] - forecastSecond[h], Tolerance);
        }
    }

    [Fact]
    public void Forecast_ShiftingTheLastObservation_MovesForecastByHandDerivedGain()
    {
        // Raising only the last observation by 1 raises w[m-1] by 1 and e[m-1] by 1, so the first forecast moves by
        // 1 + φ + θ, and each later one by a further φ^h (φ + θ): the input reaches the output through both
        // the AR and the MA term.
        var model = TrainArimaOnly();
        var parameters = model.GetParameters();
        parameters[Offset(model, "_arParameters")] = Phi;
        parameters[Offset(model, "_maParameters")] = Theta;
        model.SetParameters(parameters);

        double[] history = { 2.0, 3.0, 2.5, 4.0, 5.5, 5.0, 6.0 };
        double[] raised = (double[])history.Clone();
        raised[raised.Length - 1] += 1.0;

        var baseline = model.Forecast(new Vector<double>(history), 3);
        var moved = model.Forecast(new Vector<double>(raised), 3);

        double gain = 1.0 + Phi + Theta;
        double step = Phi + Theta;
        for (int h = 0; h < 3; h++)
        {
            Assert.Equal(gain, moved[h] - baseline[h], Tolerance);
            step *= Phi;
            gain += step;
        }
    }
}
