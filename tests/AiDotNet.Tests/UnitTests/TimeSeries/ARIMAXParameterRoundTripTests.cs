using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// ARIMAX uses the generated registry's manifest order,
/// so every get/set/with path restores the same coefficient storage and preserves forecasts.
/// </summary>
public class ARIMAXParameterRoundTripTests
{
    private const int N = 40;

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(N, 1);
        var y = new Vector<double>(N);
        double previous = 0.0;
        for (int i = 0; i < N; i++)
        {
            double exogenous = Math.Sin(0.3 * i) + 0.05 * i;
            x[i, 0] = exogenous;
            // Deterministic wobble in place of noise
            double value = 2.0 + 0.5 * exogenous + 0.3 * previous + 0.1 * Math.Cos(1.7 * i);
            y[i] = value;
            previous = value;
        }

        return (x, y);
    }

    private static ARIMAXModel<double> Trained()
    {
        var model = new ARIMAXModel<double>(new ARIMAXModelOptions<double>
        {
            AROrder = 1,
            MAOrder = 1,
            DifferenceOrder = 0,
            ExogenousVariables = 1
        });
        var (x, y) = Data();
        model.Train(x, y);
        return model;
    }

    private static void AssertSame(Vector<double> expected, Vector<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i]);
        }
    }

    [Fact]
    public void WithParameters_OfOwnParameters_LeavesForecastUnchanged()
    {
        var model = Trained();
        var (x, _) = Data();
        var parameters = model.GetParameters();
        var before = model.Predict(x);

        var copy = model.WithParameters(parameters);

        AssertSame(parameters, copy.GetParameters());
        AssertSame(before, copy.Predict(x));
    }

    [Fact]
    public void SetParameters_OfOwnParameters_LeavesForecastUnchanged()
    {
        var model = Trained();
        var (x, _) = Data();
        var parameters = model.GetParameters();
        var before = model.Predict(x);

        model.SetParameters(parameters);

        AssertSame(parameters, model.GetParameters());
        AssertSame(before, model.Predict(x));
    }

    [Fact]
    public void DistinctParameters_RoundTripThroughSetAndWith_InOneOrder()
    {
        var model = Trained();
        var (x, y) = Data();
        int count = model.GetParameters().Length;

        // AR, MA, exogenous coefficients and the intercept: 1 + 1 + 1 + 1. The training series and its regression
        // errors are state, not parameters.
        Assert.Equal(4, count);

        // Pack by durable field identity: resizable sources can occupy the manifest tail.
        // The expected coefficients and forecast remain independent of their flat offsets.
        var distinct = new Vector<double>(count);
        var slots = model.ParameterLayout.Slots;
        var assignedOffsets = new HashSet<long>();
        void Assign(string field, double value)
        {
            var slot = Assert.Single(slots.Where(item =>
                item.StableId.EndsWith("::" + field, StringComparison.Ordinal)));
            Assert.Equal(1L, slot.ParameterCount);
            Assert.True(slot.Offset.HasValue);
            Assert.True(assignedOffsets.Add(slot.Offset.Value), "Each coefficient must occupy an independent flat slot.");
            distinct[checked((int)slot.Offset.Value)] = value;
        }
        Assign("_arCoefficients", 0.1);
        Assign("_exogenousCoefficients", 0.2);
        Assign("_intercept", 0.3);
        Assign("_maCoefficients", 0.4);
        Assert.Equal(4, assignedOffsets.Count);

        var viaWith = model.WithParameters(distinct);
        AssertSame(distinct, viaWith.GetParameters());

        model.SetParameters(distinct);
        AssertSame(distinct, model.GetParameters());
        Assert.Equal(0.3, Convert.ToDouble(model.GetModelMetadata().AdditionalInfo["Intercept"]));
        // The forecast continues from what the new coefficients leave of the training series: e(t) = 0.1 e(t-1) + a(t)
        // + 0.4 a(t-1). The start value of a no longer matters after N steps (0.4^40).
        double error = 0.0, shock = 0.0;
        for (int t = 0; t < N; t++)
        {
            double next = y[t] - 0.3 - 0.2 * x[t, 0];
            shock = next - 0.1 * error - 0.4 * shock;
            error = next;
        }

        double expected = 0.1 * error + 0.4 * shock;
        var forecast = model.Predict(x);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.Equal(0.3 + 0.2 * x[i, 0] + expected, forecast[i], 12);
            expected *= 0.1;
        }

        // Both paths hold the same coefficients, so they forecast the same values
        AssertSame(model.Predict(x), viaWith.Predict(x));
    }

    [Fact]
    public void Forecast_uses_the_difference_order_it_was_fitted_with_after_the_options_change()
    {
        // Trained with d = 0, the stored regressor tail is empty. Raising DifferenceOrder on the retained options
        // object afterwards used to make the forecast difference the future rows with no tail and index -1.
        var options = new ARIMAXModelOptions<double> { AROrder = 1, MAOrder = 0, DifferenceOrder = 0, ExogenousVariables = 1 };
        var model = new ARIMAXModel<double>(options);
        var (x, y) = Data();
        model.Train(x, y);
        var future = new Matrix<double>(1, 1);
        future[0, 0] = 1.25;
        double before = model.Predict(future)[0];

        options.DifferenceOrder = 1;
        double after = model.Predict(future)[0];

        Assert.Equal(before, after);
        Assert.Equal(0, Convert.ToInt32(model.GetModelMetadata().AdditionalInfo["DifferenceOrder"]));
    }

    [Fact]
    public void A_regressor_in_large_units_keeps_the_intercept()
    {
        // ARIMAX(0, 0, 0): y = 11 + 1e-12 x exactly. The ones column is independent of x, but the rank test used to
        // compare it with the largest column's squared norm (4e24) and drop it, so the intercept was zero and the
        // forecast at x = 0 was 0 instead of 11. Expressed in units of 1e12 the same data kept it.
        var model = new ARIMAXModel<double>(new ARIMAXModelOptions<double>
        {
            AROrder = 0, MAOrder = 0, DifferenceOrder = 0, ExogenousVariables = 1,
        });
        var x = new Matrix<double>(4, 1);
        double[] regressor = { -1e12, 1e12, -1e12, 1e12 };
        for (int i = 0; i < 4; i++) x[i, 0] = regressor[i];
        model.Train(x, new Vector<double>(new[] { 10.0, 12.0, 10.0, 12.0 }));

        var future = new Matrix<double>(1, 1);
        future[0, 0] = 0.0;
        Assert.Equal(11.0, model.Predict(future)[0], 9);
        Assert.Equal(11.0, Convert.ToDouble(model.GetModelMetadata().AdditionalInfo["Intercept"]), 9);
    }

    [Fact]
    public void Metadata_returns_copies_of_the_fitted_state()
    {
        var model = Trained();
        var (x, _) = Data();
        var before = model.Predict(x);

        var info = model.GetModelMetadata().AdditionalInfo;
        foreach (string key in new[] { "ARCoefficients", "MACoefficients", "ExogenousCoefficients", "Differenced" })
        {
            var exposed = (Vector<double>)info[key];
            for (int i = 0; i < exposed.Length; i++) exposed[i] = 1e6;
        }

        AssertSame(before, model.Predict(x));
    }
}
