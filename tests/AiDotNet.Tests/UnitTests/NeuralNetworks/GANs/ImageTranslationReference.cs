using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// Reads the values that tools/reference-data/image_translation_gan_reference.py recorded from the authors' pix2pix and
/// CycleGAN code, and configures the library's models the same way.
/// </summary>
internal static class ImageTranslationReference
{
    internal const double Tolerance = 1e-8;

    internal static JsonElement Load(string file, string configuration)
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", file);
        var folder = new DirectoryInfo(AppContext.BaseDirectory);
        while (folder is not null)
        {
            foreach (string path in new[] { Path.Combine(folder.FullName, relative), Path.Combine(folder.FullName, "tests", "AiDotNet.Tests", relative) })
                if (File.Exists(path)) return JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty(configuration);
            folder = folder.Parent;
        }

        throw new FileNotFoundException(relative);
    }

    /// <summary>Applies the script's defaults and then the configuration's own settings.</summary>
    internal static TOptions Configure<TOptions>(TOptions options, JsonElement reference) where TOptions : ImageTranslationGanOptions
    {
        options.OutputChannels = 2;
        options.ImageHeight = options.ImageWidth = 32;
        options.Generator = ImageTranslationGeneratorType.UNet;
        options.UNetDepth = 5;
        options.ResidualBlocks = 2;
        options.GeneratorChannels = 1;
        options.DiscriminatorChannels = 2;
        options.DiscriminatorLayers = 2;
        options.Normalization = ImageTranslationNormalization.Batch;
        options.AdversarialLoss = AdversarialLossType.Vanilla;
        options.DropoutRate = 0.0;
        options.ConstantRateEpochs = 3;
        options.DecayEpochs = 2;
        foreach (var setting in reference.GetProperty("options").EnumerateObject())
        {
            var value = setting.Value;
            switch (setting.Name)
            {
                case "netG": options.Generator = value.GetString() == "resnet" ? ImageTranslationGeneratorType.ResNet : ImageTranslationGeneratorType.UNet; break;
                case "netD": options.Discriminator = value.GetString() == "pixel" ? ImageTranslationDiscriminatorType.Pixel : ImageTranslationDiscriminatorType.Patch; break;
                case "n_layers_D": options.DiscriminatorLayers = value.GetInt32(); break;
                case "norm":
                    options.Normalization = value.GetString() switch
                    {
                        "instance" => ImageTranslationNormalization.Instance,
                        "none" => ImageTranslationNormalization.None,
                        _ => ImageTranslationNormalization.Batch,
                    };
                    break;
                case "gan_mode":
                    options.AdversarialLoss = value.GetString() switch
                    {
                        "lsgan" => AdversarialLossType.LeastSquares,
                        "wgangp" => AdversarialLossType.Wasserstein,
                        _ => AdversarialLossType.Vanilla,
                    };
                    break;
                case "padding":
                    options.ResidualPadding = value.GetString() switch
                    {
                        "replicate" => ImageTranslationPadding.Replicate,
                        "zero" => ImageTranslationPadding.Zero,
                        _ => ImageTranslationPadding.Reflect,
                    };
                    break;
                case "output_nc": options.OutputChannels = value.GetInt32(); break;
                case "height": options.ImageHeight = value.GetInt32(); break;
                case "width": options.ImageWidth = value.GetInt32(); break;
                case "lambda_L1" when options is Pix2PixOptions pix2pix: pix2pix.L1Lambda = value.GetDouble(); break;
                case "lambda_A" when options is CycleGANOptions cycle: cycle.CycleWeightA = value.GetDouble(); break;
                case "lambda_B" when options is CycleGANOptions cycle: cycle.CycleWeightB = value.GetDouble(); break;
                case "lambda_identity" when options is CycleGANOptions cycle: cycle.IdentityWeight = value.GetDouble(); break;
                default: throw new InvalidOperationException($"The reference sets {setting.Name}, which this test does not know.");
            }
        }

        return options;
    }

    internal static double[] Values(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    internal static Tensor<double> Images(JsonElement values, int batch, int channels, ImageTranslationGanOptions options)
        => new(new[] { batch, channels, options.ImageHeight, options.ImageWidth }, new Vector<double>(Values(values)));

    internal static Tensor<double> Random(int seed, params int[] shape)
    {
        var random = new Random(seed);
        return new Tensor<double>(shape, new Vector<double>(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => random.NextDouble() * 2 - 1).ToArray()));
    }

    // The authors' fixtures include optimizer parameters only. Running statistics are saved separately.
    internal static double[] TrainableWeights(NeuralNetworkBase<double> network)
        => network.CollectTrainableParameters().SelectMany(parameter => parameter.ToArray()).ToArray();

    internal static void SetWeights(NeuralNetworkBase<double> network, JsonElement weights)
    {
        network.MaterializeParameters();
        var values = Values(weights);
        var parameters = network.CollectTrainableParameters();
        Assert.Equal(values.Length, parameters.Sum(p => p.Length));
        int offset = 0;
        foreach (var parameter in parameters)
        {
            parameter.CopyFromArray(values.AsSpan(offset, parameter.Length).ToArray());
            offset += parameter.Length;
        }
    }

    internal static void AssertClose(double[] expected, double[] actual, string what, double tolerance = Tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        double worst = 0;
        int at = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double difference = Math.Abs(expected[i] - actual[i]);
            if (difference <= worst) continue;
            worst = difference;
            at = i;
        }

        Assert.True(worst <= tolerance, $"{what}: element {at} is {actual[at]:R}, the authors' code gives {expected[at]:R}.");
        Assert.DoesNotContain(actual, double.IsNaN);
    }

    internal static void AssertSchedule(NeuralNetworkBase<double> network, ImageTranslationGanOptions options, JsonElement rates)
    {
        var optimizer = ImageTranslationNetworks<double>.Optimizer(network, options);
        foreach (double rate in Values(rates))
        {
            Assert.Equal(rate, optimizer.GetCurrentLearningRate(), 12);
            optimizer.OnEpochEnd();
        }
    }
}
