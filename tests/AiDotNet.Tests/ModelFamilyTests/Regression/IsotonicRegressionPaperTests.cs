using System;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.ModelFamilyTests.Regression.BayesianIsotonicReferences;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Isotonic regression (Barlow and Brunk 1972) against scikit-learn's IsotonicRegression: both directions and the automatic
/// one, bounds, weights with zeros, unsorted and tied inputs, and inputs outside the training range.
/// </summary>
public class IsotonicRegressionPaperTests
{
    private static JsonElement Reference => Values.Value.GetProperty("isotonic");

    private static double[] Field(string name) => Numbers(Reference.GetProperty(name));

    private static IsotonicRegressionOptions Options(JsonElement c, IsotonicOutOfRange outside = IsotonicOutOfRange.Clip) => new()
    {
        Direction = (IsotonicDirection)Enum.Parse(typeof(IsotonicDirection), c.GetProperty("direction").GetString() ?? string.Empty),
        LowerBound = Optional(c, "low"),
        UpperBound = Optional(c, "high"),
        OutOfRange = outside,
    };

    private static void Check<T>(double tolerance)
    {
        T[] Cast(double[] values) => values.Select(value => (T)Convert.ChangeType(value, typeof(T))).ToArray();
        double[] at = Field("at");
        int checkedCases = 0;
        foreach (var c in Reference.GetProperty("cases").EnumerateArray())
        {
            double[] expected = Numbers(c.GetProperty("predictions"));
            double low = c.GetProperty("minimum").GetDouble(), high = c.GetProperty("maximum").GetDouble();
            foreach (var outside in new[] { IsotonicOutOfRange.Clip, IsotonicOutOfRange.NaN })
            {
                var model = new IsotonicRegression<T>(Options(c, outside));
                var x = Column<T>(Field("x"));
                var y = new Vector<T>(Cast(Field(c.GetProperty("target").GetString() ?? string.Empty)));
                if (c.GetProperty("weighted").GetBoolean()) model.Train(x, y, new Vector<T>(Cast(Field("weights"))));
                else model.Train(x, y);

                var actual = model.Predict(Column<T>(at));
                for (int i = 0; i < at.Length; i++)
                {
                    double value = Convert.ToDouble(actual[i]);
                    bool unknown = outside == IsotonicOutOfRange.NaN && (at[i] < low || at[i] > high);
                    Assert.True(unknown ? double.IsNaN(value) : Math.Abs(expected[i] - value) <= tolerance,
                        $"{c.GetProperty("target")}, {c.GetProperty("direction")}, bounds {c.GetProperty("low")} to {c.GetProperty("high")}, " +
                        $"weighted {c.GetProperty("weighted")}, {outside}, at {at[i]}: expected {(unknown ? double.NaN : expected[i]):R}, got {value:R}.");
                }
            }

            checkedCases++;
        }

        Assert.Equal(36, checkedCases);
    }

    [Fact]
    public void Predictions_MatchScikitLearn() => Check<double>(1e-12);

    [Fact]
    public void Predictions_MatchScikitLearn_InSinglePrecision() => Check<float>(1e-5);

    [Fact]
    public void Throw_NamesTheInputOutsideTheRange()
    {
        var model = new IsotonicRegression<double>(new IsotonicRegressionOptions { OutOfRange = IsotonicOutOfRange.Throw });
        model.Train(Column<double>(Field("x")), new Vector<double>(Field("rising")));

        Assert.Equal(2, model.Predict(Column<double>(new[] { 0.5, 12.0 })).Length);
        var error = Assert.Throws<ArgumentOutOfRangeException>(() => model.Predict(Column<double>(new[] { 1.0, 12.5 })));
        Assert.Contains("Row 1", error.Message);
    }

    [Fact]
    public void SavedAndClonedModels_PredictAndRetrainAlike()
    {
        IsotonicRegression<double> Create() => new(new IsotonicRegressionOptions
        {
            Direction = IsotonicDirection.Decreasing, LowerBound = 3.0, UpperBound = 10.0, OutOfRange = IsotonicOutOfRange.NaN,
        });
        var x = Column<double>(Field("x"));
        var at = Column<double>(Field("at"));
        var y = new Vector<double>(Field("falling"));
        var model = Create();
        model.Train(x, y, new Vector<double>(Field("weights")));
        double[] expected = model.Predict(at).ToArray();
        var unweighted = Create();
        unweighted.Train(x, y);

        var loaded = new IsotonicRegression<double>();
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { loaded, Assert.IsType<IsotonicRegression<double>>(model.Clone()) })
        {
            Assert.Equal(expected, copy.Predict(at).ToArray());
            copy.Train(x, y);
            Assert.Equal(unweighted.Predict(at).ToArray(), copy.Predict(at).ToArray());
        }

        Assert.Equal(expected, model.Predict(at).ToArray());
    }

    [Fact]
    public void WeightedProjection_PreservesBothColumnsAndOptionsAcrossRestoreAndClone()
    {
        var options = new IsotonicRegressionOptions
        {
            Direction = IsotonicDirection.Auto, LowerBound = 1, UpperBound = 11, OutOfRange = IsotonicOutOfRange.Throw, Seed = 23,
        };
        var model = new IsotonicRegression<double>(options);
        var x = new Matrix<double>(new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1, 1 } });
        model.Train(x, new Vector<double>(new double[] { 2, 4, 6, 10 }), new Vector<double>(new double[] { 1, 2, 1, 4 }));

        // Weighted least squares gives (14 + 34*x0 + 60*x1) / 11. Interpolating at (0, 1/2)
        // gives 64/17, whereas the unweighted fit would give 11/3.
        var queries = new Matrix<double>(new double[,] { { 0.5, 0 }, { 0, 0.5 }, { 0.75, 0.25 }, { 0.25, 0.75 } });
        double[] expected = { 3, 64.0 / 17, 4.5, 5.5 };
        var outside = new Matrix<double>(new double[,] { { 2, 2 } });
        var restored = new IsotonicRegression<double>();
        restored.Deserialize(model.Serialize());
        var clone = Assert.IsType<IsotonicRegression<double>>(model.Clone());
        foreach (var instance in new[] { model, restored, clone })
        {
            var actual = instance.Predict(queries).ToArray();
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < actual.Length; i++) Assert.Equal(expected[i], actual[i], 10);
            Assert.Throws<ArgumentOutOfRangeException>(() => instance.Predict(outside));
            Assert.Throws<ArgumentException>(() => instance.Predict(new Matrix<double>(1, 3)));
            Assert.Throws<ArgumentException>(() => instance.Predict(new Matrix<double>(1, 1)));
            var settings = Assert.IsType<IsotonicRegressionOptions>(instance.GetOptions());
            Assert.Equal(options.Seed, settings.Seed);
            Assert.Equal(options.Direction, settings.Direction);
            Assert.Equal(options.LowerBound, settings.LowerBound);
            Assert.Equal(options.UpperBound, settings.UpperBound);
        }

        Assert.IsType<IsotonicRegressionOptions>(clone.GetOptions()).OutOfRange = IsotonicOutOfRange.Clip;
        Assert.Equal(10.0, clone.Predict(outside)[0], 10);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Predict(outside));
    }

    [Fact]
    public void Auto_UsesIncreasingProjectionEvenWhenTheRankSignIsNegative()
    {
        var model = new IsotonicRegression<double>(new() { Direction = IsotonicDirection.Auto });
        var x = new Matrix<double>(new double[,] { { 1, 0 }, { 2, 0 }, { 3, 0 }, { 4, 0 }, { 5, 0 }, { 6, 0 } });
        model.Train(x, new Vector<double>(new double[] { 5, 4, 3, 2, 1, 100 }));
        Assert.Equal(new double[] { 3, 3, 3, 3, 3, 100 }, model.Predict(x).ToArray());
    }

    [Fact]
    public void Auto_ExcludesZeroWeightRowsFromDirectionAndRange()
    {
        var model = new IsotonicRegression<double>(new() { Direction = IsotonicDirection.Auto, OutOfRange = IsotonicOutOfRange.Throw });
        model.Train(Column<double>(new double[] { 1, 2, 3, 4, 5 }), new Vector<double>(new double[] { 1, 2, -1, -2, -3 }),
            new Vector<double>(new double[] { 1, 1, 0, 0, 0 }));
        Assert.Equal(new double[] { 1, 2 }, model.Predict(Column<double>(new double[] { 1, 2 })).ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Predict(Column<double>(new double[] { 5 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Predict(Column<double>(new double[] { 0 })));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void NonFiniteInputs_AreRejectedBeforePooling(double bad)
    {
        var model = new IsotonicRegression<double>();
        var x = Column<double>(new[] { 1.0, 2.0 });
        var y = new Vector<double>(new[] { 1.0, 2.0 });
        var weights = new Vector<double>(new[] { 1.0, 1.0 });
        var badX = Column<double>(new[] { 1.0, bad });
        var badY = new Vector<double>(new[] { 1.0, bad });
        Assert.Throws<ArgumentException>(() => model.Train(badX, y));
        Assert.Throws<ArgumentException>(() => model.Train(x, badY));
        Assert.Throws<ArgumentException>(() => model.Train(badX, y, weights));
        Assert.Throws<ArgumentException>(() => model.Train(x, badY, weights));
    }

    [Fact]
    public void FailedRefit_PreservesPreviouslyFittedProjectionAndLine()
    {
        var model = new IsotonicRegression<double>();
        var x = new Matrix<double>(new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1, 1 } });
        var y = new Vector<double>(new double[] { 2, 4, 6, 8 });
        model.Train(x, y);
        var expected = model.Predict(x).ToArray();

        Assert.Throws<ArgumentException>(() => model.Train(x, new Vector<double>(new[] { 1.0, 2.0, 3.0, double.NaN })));
        Assert.Equal(expected, model.Predict(x).ToArray());
        Assert.IsType<IsotonicRegressionOptions>(model.GetOptions()).Direction = (IsotonicDirection)int.MaxValue;
        Assert.Throws<ArgumentException>(() => model.Train(Column<double>(new double[] { 1, 2, 3, 4 }), y));
        Assert.Equal(expected, model.Predict(x).ToArray());
    }

    [Fact]
    public void WeightedProjection_SurvivesSavingAndCloning()
    {
        var x = new Matrix<double>(new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1, 1 }, { 4, 4 } });
        var y = new Vector<double>(new[] { 10.0, 12.0, 13.0, 15.0, -100.0 });
        var model = new IsotonicRegression<double>(new IsotonicRegressionOptions
        {
            Direction = IsotonicDirection.Auto,
            OutOfRange = IsotonicOutOfRange.Throw
        });
        model.Train(x, y, new Vector<double>(new[] { 1.0, 2.0, 3.0, 1.0, 0.0 }));
        var restored = new IsotonicRegression<double>();
        restored.Deserialize(model.Serialize());
        var clone = Assert.IsType<IsotonicRegression<double>>(model.Clone());
        foreach (var copy in new[] { model, restored, clone })
        {
            var predictions = copy.Predict(new Matrix<double>(new double[,] { { 1, 0 }, { 0, 1 }, { 0.5, 0.5 } }));
            Assert.Equal(12.0, predictions[0], 8);
            Assert.Equal(13.0, predictions[1], 8);
            Assert.Equal(12.5, predictions[2], 8);
            Assert.Throws<ArgumentException>(() => copy.Predict(new Matrix<double>(1, 1)));
            Assert.Throws<ArgumentOutOfRangeException>(() => copy.Predict(new Matrix<double>(new double[,] { { 4, 4 } })));
            Assert.Equal(IsotonicDirection.Auto, Assert.IsType<IsotonicRegressionOptions>(copy.GetOptions()).Direction);
        }
        Assert.NotSame(model.GetOptions(), clone.GetOptions());
    }

    [Fact]
    public void ZeroWeightRows_DoNotSetDirectionOrExtendTheTrainingRange()
    {
        var x = Column<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0 });
        var y = new Vector<double>(new[] { 1.0, 2.0, -1.0, -2.0, -3.0 });
        var model = new IsotonicRegression<double>(new IsotonicRegressionOptions
        {
            Direction = IsotonicDirection.Auto,
            OutOfRange = IsotonicOutOfRange.Throw
        });
        model.Train(x, y, new Vector<double>(new[] { 1.0, 1.0, 0.0, 0.0, 0.0 }));
        Assert.Equal(1.5, model.Predict(Column<double>(new[] { 1.5 }))[0], 10);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Predict(Column<double>(new[] { 0.0 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Predict(Column<double>(new[] { 5.0 })));
        Assert.ThrowsAny<ArgumentException>(() => model.Train(x, y, new Vector<double>(5)));
        Assert.ThrowsAny<ArgumentException>(() => model.Train(x, y, new Vector<double>(new[] { 1.0, -1.0, 1.0, 1.0, 1.0 })));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.PositiveInfinity)]
    public void TrainingRejectsNonFiniteValues(double invalid)
    {
        var model = new IsotonicRegression<double>();
        var features = new[] { 1.0, 2.0, 3.0 };
        var invalidValues = new[] { 1.0, invalid, 3.0 };
        Assert.Throws<ArgumentException>(() => model.Train(Column<double>(invalidValues), new Vector<double>(features)));
        Assert.Throws<ArgumentException>(() => model.Train(Column<double>(features), new Vector<double>(invalidValues)));
    }

    [Fact]
    public void InvalidSettings_AreRejected()
    {
        var x = Column<double>(Field("x"));
        var y = new Vector<double>(Field("rising"));
        Assert.Throws<ArgumentException>(
            () => new IsotonicRegression<double>(new IsotonicRegressionOptions { LowerBound = 2.0, UpperBound = 1.0 }).Train(x, y));

        Assert.Throws<ArgumentException>(() => new IsotonicRegression<double>(new() { LowerBound = double.NaN }).Train(x, y));
        Assert.Throws<ArgumentException>(() => new IsotonicRegression<double>(new() { UpperBound = double.NaN }).Train(x, y));
        var model = new IsotonicRegression<double>();
        Assert.Throws<ArgumentException>(() => model.Train(x, y, new Vector<double>(x.Rows)));
        Assert.Throws<ArgumentException>(() => model.Train(x, y, new Vector<double>(Enumerable.Repeat(-1.0, x.Rows).ToArray())));

        var two = new Matrix<double>(x.Rows, 2);
        for (int i = 0; i < x.Rows; i++)
        {
            two[i, 0] = x[i, 0];
            two[i, 1] = i % 3;
        }

        Assert.Throws<ArgumentException>(
            () => new IsotonicRegression<double>(new IsotonicRegressionOptions { Direction = IsotonicDirection.Decreasing }).Train(two, y));
    }
}
