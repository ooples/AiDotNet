using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms;
using AiDotNet.Data.Transforms.Numeric;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Data;

/// <summary>
/// A built model remembers the transform of its data loader: what it learned from the training rows, for new inputs,
/// after saving and loading, and switched off when the inputs are transformed already.
/// </summary>
public class LoaderTransformTests
{
    private const int Rows = 40;

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        });

    /// <summary>Records the distinct rows it is trained on.</summary>
    private sealed class RecordingNetwork : FeedForwardNeuralNetwork<double>
    {
        public RecordingNetwork() : base(Architecture())
        {
        }

        public Dictionary<double, (double First, double Second)> Trained { get; } = new();

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            for (int i = 0; i < input.Shape[0]; i++) Trained[expectedOutput[i, 0]] = (input[i, 0], input[i, 1]);
            base.Train(input, expectedOutput);
        }
    }

    // An outlier in every tenth row makes the statistics of the training rows differ from those of all rows.
    private static double First(int row) => row + (row % 10 == 0 ? 500.0 * (row + 1) : 0.0);

    private static double Second(int row) => 100.0 - (3.0 * row);

    /// <summary>The label is the row number, so a trained row can be traced back to its raw values.</summary>
    private static (Tensor<double> X, Tensor<double> Y) Data()
    {
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = First(i);
            x[i, 1] = Second(i);
            y[i, 0] = i;
        }

        return (x, y);
    }

    private static TransformedDataLoader<double> Loader(ITransform<double[], double[]> transform)
    {
        var (x, y) = Data();
        return new TransformedDataLoader<double>(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y), transform);
    }

    private static async Task<(AiModelResult<double, Tensor<double>, Tensor<double>> Result, RecordingNetwork Network)> Record(
        TransformedDataLoader<double> loader, bool timesTen = false)
    {
        var network = new RecordingNetwork();
        return (await Build(loader, network, timesTen), network);
    }

    private static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        TransformedDataLoader<double> loader, FeedForwardNeuralNetwork<double> network, bool timesTen = false)
    {
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 2, BatchSize = 8 }));
        if (timesTen) builder.ConfigurePreprocessing(new TimesTen());
        return await builder.BuildAsync();
    }

    /// <summary>A preprocessing step that shows the order of the steps: it does not commute with a shift.</summary>
    private sealed class TimesTen : IDataTransformer<double, Tensor<double>, Tensor<double>>
    {
        public bool IsFitted { get; private set; }

        public int[]? ColumnIndices => null;

        public bool SupportsInverseTransform => false;

        public void Fit(Tensor<double> data) => IsFitted = true;

        public Tensor<double> Transform(Tensor<double> data)
            => new(data.ToArray().Select(value => value * 10.0).ToArray(), data.Shape.ToArray());

        public Tensor<double> FitTransform(Tensor<double> data)
        {
            Fit(data);
            return Transform(data);
        }

        public Tensor<double> InverseTransform(Tensor<double> data) => throw new NotSupportedException();

        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null) => inputFeatureNames ?? Array.Empty<string>();
    }

    private static (double Mean, double Deviation) Statistics(IEnumerable<double> values)
    {
        var list = values.ToList();
        double mean = list.Average();
        return (mean, Math.Sqrt(list.Average(v => (v - mean) * (v - mean))));
    }

    [Fact(Timeout = 120000)]
    public async Task AnUnfittedTransform_LearnsFromTheTrainingRowsOnly()
    {
        await Task.Yield();
        var (result, network) = await Record(Loader(new StandardScaleTransform<double>()));
        var rows = network.Trained.Keys.Select(label => (int)label).ToList();
        Assert.InRange(rows.Count, 10, Rows - 5);

        var first = Statistics(rows.Select(First));
        var second = Statistics(rows.Select(Second));
        Assert.NotEqual(Statistics(Enumerable.Range(0, Rows).Select(First)).Mean, first.Mean, 1);
        foreach (int row in rows)
        {
            Assert.Equal((First(row) - first.Mean) / first.Deviation, network.Trained[row].First, 9);
            Assert.Equal((Second(row) - second.Mean) / second.Deviation, network.Trained[row].Second, 9);
        }

        // New inputs go through the same statistics.
        var raw = new Tensor<double>(new[] { 7.0, 900.0 }, new[] { 1, 2 });
        var scaled = new Tensor<double>(
            new[] { (7.0 - first.Mean) / first.Deviation, (900.0 - second.Mean) / second.Deviation }, new[] { 1, 2 });
        double predicted = result.Predict(raw).ToArray()[0];
        result.TransformNewInputs = NewInputTransformation.Off;
        Assert.Equal(result.Predict(scaled).ToArray()[0], predicted, 9);
        Assert.NotEqual(result.Predict(raw).ToArray()[0], predicted, 3);
    }

    [Fact(Timeout = 120000)]
    public async Task ReadingTheLoaderFirst_DoesNotLeakTheOtherRowsIntoTheBuild()
    {
        await Task.Yield();
        var loader = Loader(new StandardScaleTransform<double>());
        Assert.Equal(0.0, loader.Features.ToArray().Average(), 9);

        var (train, validation, test) = loader.Split(0.5, 0.25, seed: 3);
        Assert.Equal(0.0, train.Features.ToArray().Average(), 9);
        Assert.True(Math.Abs(validation.Features.ToArray().Concat(test.Features.ToArray()).Average()) > 1e-6);

        var (_, network) = await Record(loader);
        Assert.Equal(0.0, network.Trained.Values.Average(row => row.First), 9);
    }

    [Fact(Timeout = 120000)]
    public async Task TheLoadersTransform_ComesBeforePreprocessingAndRunsOnce()
    {
        await Task.Yield();
        var (_, network) = await Record(Loader(new NormalizeTransform<double>(1.0, 1.0, 2)), timesTen: true);
        Assert.NotEmpty(network.Trained);
        Assert.All(network.Trained, row => Assert.Equal((First((int)row.Key) - 1.0) * 10.0, row.Value.First, 9));
    }

    [Fact(Timeout = 120000)]
    public async Task TheTransform_SurvivesSavingAndLoading_AndCanStillBeSwitchedOff()
    {
        await Task.Yield();
        var result = await Build(Loader(new Compose<double[]>(
            new StandardScaleTransform<double>(), new IdentityTransform<double[]>(),
            new MinMaxScaleTransform<double>(-2.0, 3.0), new NormalizeTransform<double>(0.5, 2.0, 2))),
            new FeedForwardNeuralNetwork<double>(Architecture()));
        var (x, _) = Data();
        var expected = result.Predict(x).ToArray();

        var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
        clone.TransformNewInputs = NewInputTransformation.Off;
        Assert.Equal(NewInputTransformation.Automatic, result.TransformNewInputs);
        Assert.NotEqual(expected, clone.Predict(x).ToArray());

        var loaded = SaveAndLoad(result);
        Assert.Equal(NewInputTransformation.Automatic, loaded.TransformNewInputs);
        Assert.Equal(expected, loaded.Predict(x).ToArray());

        var switchedOff = SaveAndLoad(clone);
        Assert.Equal(NewInputTransformation.Off, switchedOff.TransformNewInputs);
        Assert.Equal(clone.Predict(x).ToArray(), switchedOff.Predict(x).ToArray());
        switchedOff.TransformNewInputs = NewInputTransformation.On;
        Assert.Equal(expected, switchedOff.Predict(x).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ALambda_IsRefusedWhenSaving_UnlessNewInputsAreNotTransformed()
    {
        await Task.Yield();
        var loader = Loader(new LambdaTransform<double[], double[]>(row => row.Select(value => value / 100.0).ToArray()));
        var result = await Build(loader, new FeedForwardNeuralNetwork<double>(Architecture()));
        var error = Assert.Throws<NotSupportedException>(() => SaveAndLoad(result));
        Assert.Contains("LambdaTransform", error.Message);

        loader.TransformNewInputs = NewInputTransformation.Off;
        var plain = await Build(loader, new FeedForwardNeuralNetwork<double>(Architecture()));
        Assert.Equal(NewInputTransformation.Off, plain.TransformNewInputs);
        var loaded = SaveAndLoad(plain);
        var (x, _) = Data();
        Assert.Equal(plain.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        Assert.Throws<InvalidOperationException>(() => loaded.TransformNewInputs = NewInputTransformation.On);
    }

    /// <summary>A transform a user might write, with one setting.</summary>
    private sealed class DivideBy : ITransform<double[], double[]>, ISavableTransform
    {
        private double _divisor;

        public DivideBy(double divisor) => _divisor = divisor;

        public double[] Apply(double[] input) => input.Select(value => value / _divisor).ToArray();

        public string SaveSettings() => _divisor.ToString("R", System.Globalization.CultureInfo.InvariantCulture);

        public void LoadSettings(string settings)
            => _divisor = double.Parse(settings, System.Globalization.CultureInfo.InvariantCulture);
    }

    private sealed class OtherTransform : ITransform<double[], double[]>, ISavableTransform
    {
        public double[] Apply(double[] input) => input;

        public string SaveSettings() => string.Empty;

        public void LoadSettings(string settings)
        {
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AUsersOwnTransform_IsSavedAndHandedInAgain()
    {
        await Task.Yield();
        var result = await Build(
            Loader(new Compose<double[]>(new DivideBy(100.0), new StandardScaleTransform<double>(), new DivideBy(4.0))),
            new FeedForwardNeuralNetwork<double>(Architecture()));
        var (x, _) = Data();
        var expected = result.Predict(x).ToArray();

        // Saving a loaded model again keeps the settings, although the class is still missing.
        var loaded = SaveAndLoad(SaveAndLoad(result));
        Assert.Contains(nameof(DivideBy), Assert.Throws<InvalidOperationException>(() => loaded.Predict(x)).Message);
        Assert.Contains(nameof(DivideBy), Assert.Throws<ArgumentException>(() => loaded.RestoreTransform(new OtherTransform())).Message);

        loaded.RestoreTransform(new DivideBy(1.0));
        Assert.Throws<InvalidOperationException>(() => loaded.Predict(x));
        loaded.RestoreTransform(new DivideBy(1.0));
        Assert.Equal(expected, loaded.Predict(x).ToArray());
        Assert.Throws<InvalidOperationException>(() => loaded.RestoreTransform(new DivideBy(1.0)));
    }

    [Fact]
    public void AnUnfittedTransform_CannotBeApplied()
    {
        Assert.Throws<InvalidOperationException>(() => new StandardScaleTransform<double>().Apply(new[] { 1.0 }));
        Assert.Throws<InvalidOperationException>(() => new MinMaxScaleTransform<float>().Apply(new[] { 1f }));
        var unfitted = new Compose<double[]>(new StandardScaleTransform<double>(), new MinMaxScaleTransform<double>());
        Assert.False(unfitted.IsFitted);

        var fitted = unfitted.Fit(new[] { new[] { 1.0 }, new[] { 3.0 }, new[] { 5.0 } });
        Assert.False(unfitted.IsFitted);
        Assert.Equal(0.25, fitted.Apply(new[] { 2.0 })[0], 12);
    }

    private static AiModelResult<double, Tensor<double>, Tensor<double>> SaveAndLoad(
        AiModelResult<double, Tensor<double>, Tensor<double>> result)
    {
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aimodel");
        try
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(path);
                return AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(
                    path, _ => new FeedForwardNeuralNetwork<double>(Architecture()));
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
