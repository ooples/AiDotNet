using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms;
using AiDotNet.Data.Transforms.Numeric;
using AiDotNet.Data.Vision;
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
/// A model trained on images scaled to 0..1 recognises whether new images are scaled, says so when it cannot tell, and
/// decides the same way after saving and loading.
/// </summary>
public class PixelScalingTests
{
    private static Tensor<double> Row(params double[] values) => new(values, new[] { 1, values.Length });

    [Theory(Timeout = 60000)]
    [InlineData(new[] { 0.0, 0.5, 1.0 }, false, false)]
    [InlineData(new[] { 0.0, 0.3, 1.02 }, false, false)] // Overshoot of resizing.
    [InlineData(new[] { -0.7, 0.3, 1.7 }, false, false)]
    [InlineData(new[] { 0.0, 0.5, 2.0 }, false, false)]
    [InlineData(new[] { 0.0, 0.5, 2.01 }, true, false)]
    [InlineData(new[] { 0.0, 128.0, 255.0 }, true, false)]
    [InlineData(new[] { -0.5, 12.0, 434.9 }, true, false)]
    [InlineData(new[] { 0.0, 12.0, 435.1 }, false, true)]
    [InlineData(new[] { 0.0, 65535.0 }, false, true)]
    [InlineData(new[] { -2.1, 0.0, 2.6 }, false, true)] // Mean and standard deviation.
    [InlineData(new[] { -1.0, 0.25, 1.0 }, false, true)]
    [InlineData(new[] { -5.0, 200.0 }, false, true)]
    [InlineData(new[] { 0.0, 0.5, double.NaN }, false, true)]
    [InlineData(new[] { 0.0, 1.0, 1.0 }, false, true)] // A mask, or an almost black image.
    [InlineData(new[] { 0.0, 0.0, 0.0 }, false, true)]
    [InlineData(new[] { 0.0, 1.0, 2.0 }, false, true)]
    public async Task Automatic_DecidesByTheValues(double[] values, bool divided, bool noticed)
    {
        await Task.Yield();
        var result = InputScaling.Pixels(true).Prepare(Row(values), NewInputTransformation.Automatic, out string? notice);
        Assert.Equal(divided ? values.Select(value => value / 255.0).ToArray() : values, result.ToArray());
        Assert.Equal(noticed, notice is not null);
    }

    [Fact(Timeout = 60000)]
    public async Task ABatch_IsDecidedAsAWhole()
    {
        await Task.Yield();
        var batch = new Tensor<float>(new[] { 0f, 1f, 200f, 255f }, new[] { 2, 2 });
        var result = InputScaling.Pixels(true).Prepare(batch, NewInputTransformation.Automatic, out string? notice);
        Assert.Equal(new[] { 0f, (float)(1 / 255.0), (float)(200 / 255.0), 1f }, result.ToArray());
        Assert.Null(notice);
        Assert.Equal(new[] { 0f, 1f, 200f, 255f }, batch.ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task OnAndOff_IgnoreTheValues()
    {
        await Task.Yield();
        var scaling = InputScaling.Pixels(true);
        Assert.Equal(new[] { 0.0, 1.0 / 255.0 }, scaling.Prepare(Row(0, 1), NewInputTransformation.On, out string? on).ToArray());
        Assert.Equal(new[] { 0.0, 255.0 }, scaling.Prepare(Row(0, 255), NewInputTransformation.Off, out string? off).ToArray());
        Assert.Null(on);
        Assert.Null(off);
    }

    [Fact(Timeout = 60000)]
    public async Task ALoweredMinimum_AcceptsNegativePixels_AndTheOthersDoNotMoveIt()
    {
        await Task.Yield();
        var strict = InputScaling.Pixels(true).With(new PixelValueLimits(scaledMaximum: 3, pixelMaximum: 600));
        Assert.Equal(new[] { -5.0, 200.0 }, strict.Prepare(Row(-5, 200), NewInputTransformation.Automatic, out string? refused).ToArray());
        Assert.NotNull(refused);
        Assert.Equal(new[] { 2.5, 0.0 }, strict.Prepare(Row(2.5, 0), NewInputTransformation.Automatic, out _).ToArray());
        Assert.Equal(new[] { 599.0 / 255.0, 0.0 }, strict.Prepare(Row(599, 0), NewInputTransformation.Automatic, out _).ToArray());

        var wide = InputScaling.Pixels(true).With(new PixelValueLimits(minimumValue: -10));
        Assert.Equal(new[] { -5.0 / 255.0, 200.0 / 255.0 },
            wide.Prepare(Row(-5, 200), NewInputTransformation.Automatic, out string? accepted).ToArray());
        Assert.Null(accepted);
    }

    [Theory(Timeout = 60000)]
    [InlineData(0.99, 435, -0.71)]
    [InlineData(double.NaN, 435, -0.71)]
    [InlineData(double.PositiveInfinity, 435, -0.71)]
    [InlineData(2, 2, -0.71)]
    [InlineData(2, double.NaN, -0.71)]
    [InlineData(2, double.PositiveInfinity, -0.71)]
    [InlineData(2, 435, 0.01)]
    [InlineData(2, 435, double.NaN)]
    [InlineData(2, 435, double.NegativeInfinity)]
    public async Task LimitsOutOfOrder_AreRefused(double scaled, double pixels, double minimum)
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new PixelValueLimits(scaled, pixels, minimum));
    }

    [Fact(Timeout = 60000)]
    public async Task RawPixelsSoundAndColourColumns_HaveTheirOwnRule()
    {
        await Task.Yield();
        var raw = InputScaling.Pixels(false);
        Assert.Equal(new[] { 0.0, 200.0 }, raw.Prepare(Row(0, 200), NewInputTransformation.Automatic, out string? fits).ToArray());
        Assert.Null(fits);
        Assert.Equal(new[] { 0.25, 1.0 }, raw.Prepare(Row(0.25, 1), NewInputTransformation.Automatic, out string? tooSmall).ToArray());
        Assert.NotNull(tooSmall);

        var sound = InputScaling.Audio(true);
        Assert.Equal(new[] { -1.0, 1.0 }, sound.Prepare(Row(-1, 1), NewInputTransformation.Automatic, out string? scaled).ToArray());
        Assert.Null(scaled);
        Assert.Equal(new[] { -900.0, 3.0 }, sound.Prepare(Row(-900, 3), NewInputTransformation.Automatic, out string? loud).ToArray());
        Assert.NotNull(loud);
        Assert.Throws<InvalidOperationException>(() => sound.Require(NewInputTransformation.On));

        // Coordinates may be negative and large; only the colours decide and are divided.
        var points = InputScaling.PixelColumns(true, first: 1, count: 2);
        Assert.Equal(new[] { -900.0, 51.0 / 255.0, 1.0, 7.0 },
            points.Prepare(Row(-900, 51, 255, 7), NewInputTransformation.Automatic, out string? cloud).ToArray());
        Assert.Null(cloud);
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
        // The image loaders hand out images with the channel last: [2, 2, 1].
        inputDepth: 2, inputHeight: 2, inputWidth: 1, outputSize: 2,
        layers: new List<ILayer<double>>
        {
            new FlattenLayer<double>(),
            new DenseLayer<double>(2, activationFunction: new IdentityActivation<double>()),
        });

    private static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        IInputOutputDataLoader<double, Tensor<double>, Tensor<double>> loader)
    {
        var network = new FeedForwardNeuralNetwork<double>(Architecture());
        return await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 2, BatchSize = 8 }))
            .BuildAsync();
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

    private static Tensor<double> Image(params double[] pixels) => new(pixels, new[] { 1, 2, 2, 1 });

    [Fact(Timeout = 120000)]
    public async Task AFolderOfImages_GivesAModelThatTakesBothRanges()
    {
        string root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        try
        {
            for (int i = 0; i < 24; i++)
            {
                string folder = Path.Combine(root, i % 2 == 0 ? "even" : "odd");
                Directory.CreateDirectory(folder);
                byte[] header = Encoding.ASCII.GetBytes("P5\n2 2\n255\n");
                File.WriteAllBytes(Path.Combine(folder, $"{i:D2}.pgm"),
                    header.Concat(new[] { (byte)(10 * i), (byte)(255 - i), (byte)128, (byte)i }).ToArray());
            }

            var loader = new ImageFolderDataset<double>(new ImageFolderDatasetOptions
            {
                RootDirectory = root, Extensions = new[] { ".pgm" }, ImageWidth = 2, ImageHeight = 2, Channels = 1,
            })
            {
                PixelValueLimits = new PixelValueLimits(scaledMaximum: 1.5),
            };
            var result = await Build(loader);
            Assert.InRange(loader.Features.ToArray().Max(), 0.9, 1.0);
            Assert.Equal(NewInputTransformation.Automatic, result.TransformNewInputs);
            Assert.Equal(1.5, result.PixelValueLimits.ScaledMaximum);
            Assert.Contains("0 to 1", Assert.IsType<string>(result.GetModelMetadata().Properties["TrainedInputRange"]));

            double[] pixels = { 20, 250, 128, 3 };
            var raw = Image(pixels);
            var scaled = Image(pixels.Select(value => value / 255.0).ToArray());
            double[] expected = result.Predict(scaled).ToArray();
            Assert.Equal(expected, result.Predict(raw).ToArray());
            Assert.False(result.GetModelMetadata().Properties.ContainsKey("NewInputsNotice"));

            var off = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
            off.TransformNewInputs = NewInputTransformation.Off;
            Assert.NotEqual(expected, off.Predict(raw).ToArray());

            result.Predict(Image(0, 1, 1, 0));
            Assert.True(result.GetModelMetadata().Properties.ContainsKey("NewInputsNotice"));

            var loaded = SaveAndLoad(result);
            Assert.Equal(1.5, loaded.PixelValueLimits.ScaledMaximum);
            Assert.True(loaded.GetModelMetadata().Properties.ContainsKey("NewInputsNotice"));
            Assert.Equal(expected, loaded.Predict(raw).ToArray());
            Assert.Equal(expected, loaded.Predict(scaled).ToArray());

            // The parts of a split know what was done to their images.
            var part = await Build(loader.Split(0.7, 0.15, seed: 1).Train);
            Assert.Equal(part.Predict(scaled).ToArray(), part.Predict(raw).ToArray());
            Assert.Equal(1.5, part.PixelValueLimits.ScaledMaximum);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AnImageDatasetsTransform_LearnsFromTrainingImagesAndRunsOnNewOnes()
    {
        double[][] images = Enumerable.Range(0, 40)
            .Select(i => new[] { i, 100.0 - i, i % 10 == 0 ? 5000.0 * (i + 1) : i, 7.0 * i }).ToArray();
        int[] labels = Enumerable.Range(0, 40).Select(i => i % 2).ToArray();
        ImageClassificationDataset<double> Dataset() => new(images, labels, 2, 2, 1, new StandardScaleTransform<double>());

        var (train, validation, _) = Loaded(Dataset()).Split(0.5, 0.25, seed: 3);
        Assert.Equal(0.0, train.Features.ToArray().Average(), 9);
        Assert.True(Math.Abs(validation.Features.ToArray().Average()) > 1e-6);

        var built = await Build(train);
        var raw = Image(images[3]);
        var prepared = Assert.IsAssignableFrom<IPreparedInputs<double>>(train).AppliedTransform;
        Assert.NotNull(prepared);
        double[] predicted = built.Predict(raw).ToArray();
        built.TransformNewInputs = NewInputTransformation.Off;
        Assert.Equal(predicted, built.Predict(prepared?.Apply(raw) ?? raw).ToArray());
        Assert.NotEqual(predicted, built.Predict(raw).ToArray());

        var direct = await Build(Dataset());
        Assert.Equal(NewInputTransformation.Automatic, direct.TransformNewInputs);
        Assert.Equal(direct.Predict(raw).ToArray(), SaveAndLoad(direct).Predict(raw).ToArray());
    }

    private static ImageClassificationDataset<double> Loaded(ImageClassificationDataset<double> dataset)
    {
        dataset.LoadAsync().GetAwaiter().GetResult();
        return dataset;
    }
}
