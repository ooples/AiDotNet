using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Finance.Base;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.IntegrationTests.Finance;

/// <summary>
/// Every neural, state-space and transformer forecaster, found by reflection, trained through AiModelBuilder: the saved, loaded
/// and cloned model must forecast exactly like the trained one. The foundation and graph forecasters are not covered here.
/// </summary>
public class ForecasterFacadeRoundTripTests
{
    private const int Rows = 12;
    private static readonly string[] Families = { "Neural", "StateSpace", "Transformers" };

    public static TheoryData<string> Forecasters()
    {
        var names = new TheoryData<string>();
        foreach (var type in Types()) names.Add(type.Name.Split('`')[0]);
        return names;
    }

    private static Type[] Types() => FinanceModelTestFactory.GetForecastingModelTypes<double>()
        .Where(type => typeof(ForecastingModelBase<double>).IsAssignableFrom(type)
            && Families.Any(family => type.Namespace == "AiDotNet.Finance.Forecasting." + family))
        .ToArray();

    private static ForecastingModelBase<double> Create(string name)
    {
        var type = Types().Single(t => t.Name.Split('`')[0] == name);
        return (ForecastingModelBase<double>)FinanceModelTestFactory.CreateNativeModel<double>(type, options =>
        {
            void Set(string property, object value)
            {
                var target = options.GetType().GetProperty(property, BindingFlags.Public | BindingFlags.Instance);
                if (target is { CanWrite: true }) target.SetValue(options, value);
            }

            // Two passes over 12 rows are enough: the test compares copies of one model, not accuracy.
            Set("Seed", 11);
            Set("Epochs", 2);
            Set("BatchSize", 4);
        });
    }

    // Positive values, which a count model such as DeepAR accepts as well.
    private static Tensor<double> Series(int[] shape)
    {
        int length = shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<double>(shape, new Vector<double>(
            Enumerable.Range(0, length).Select(i => 2 + Math.Sin(0.37 * i) + 0.3 * Math.Cos(1.7 * i)).ToArray()));
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Forecasters))]
    public async Task ThroughTheBuilder_ItTrainsPredictsSavesLoadsAndClones(string name)
    {
        var model = Create(name);
        var x = Series(new[] { Rows, model.SequenceLength, model.NumFeatures });
        int[] forecastShape = model.Predict(x).Shape.ToArray();
        Assert.Equal(Rows, forecastShape[0]);
        double[] untrained = model.GetParameters().ToArray();

        var result = await new Builder().ConfigureModel(model).ConfigureDataLoader(DataLoaders.FromTensors(x, Series(forecastShape))).BuildAsync();

        double[] trained = result.GetParameters().ToArray();
        Assert.All(trained, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.NotEqual(untrained, trained);

        // Every copy is made before the first forecast, so a model that draws its forecasts draws the same ones.
        string file = Path.Combine(Path.GetTempPath(), $"forecaster-{Guid.NewGuid():N}.aimf");
        try
        {
            new Builder().SaveModel(result, file);
            var copies = new[]
            {
                (Name: "loaded from bytes", Copy: new Builder().DeserializeModel(result.Serialize())),
                (Name: "loaded from a file", Copy: new Builder().LoadModel(file)),
                (Name: "cloned", Copy: (AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>)result.Clone()),
                (Name: "deep copied", Copy: (AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>)result.DeepCopy()),
            };

            double[] expected = result.Predict(x).ToArray();
            Assert.All(expected, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
            foreach (var (how, copy) in copies)
            {
                Assert.True(trained.SequenceEqual(copy.GetParameters().ToArray()), $"{name} {how} has other weights.");
                Assert.True(expected.SequenceEqual(copy.Predict(x).ToArray()), $"{name} {how} forecasts differently.");
            }
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void TheTheory_CoversEveryFamily()
        => Assert.All(Families, family => Assert.Contains(Types(), type => type.Namespace == "AiDotNet.Finance.Forecasting." + family));
}
