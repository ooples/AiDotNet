using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Helpers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Licensing;

/// <summary>
/// #425 Phase 1 through the facade: metadata configured with <c>ConfigureExport</c> lands in the AIMF header that
/// <c>AiModelBuilder.SaveModel</c> writes, can be read back without loading the model, and the file still loads.
/// </summary>
[Collection("License")]
public class AiModelBuilderModelMetadataTests : IDisposable
{
    private readonly string? _originalEnvVar = Environment.GetEnvironmentVariable("AIDOTNET_LICENSE_KEY");

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", _originalEnvVar);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SaveModel_WritesConfiguredMetadata_AndTheFileLoadsBack()
    {
        await System.Threading.Tasks.Task.Yield();
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", LicenseTestSupport.ValidOfflineKey("metadata425"));
        var (x, y) = CreateLinearDataset(samples: 40, features: 3, seed: 42);
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureExport(new ExportConfig
        {
            ModelName = "linear-demo",
            ModelVersion = "1.0.0",
            License = "Apache-2.0",
            Authors = new List<string> { "AiDotNet tests" },
            Tags = new List<string> { "regression" },
            Properties = new Dictionary<string, string> { ["seed"] = "42" }
        });

        string path = Path.Combine(Path.GetTempPath(), $"aimf-metadata-{Guid.NewGuid():N}.aimf");
        try
        {
#if NET471
            // Documented contract (ModelPayloadEncryption): AIMF payload encryption needs AES-GCM, so the
            // net462/net471/netstandard2.0 builds refuse to save an encrypted model.
            var refused = Assert.Throws<PlatformNotSupportedException>(() => builder.SaveModel(result, path));
            Assert.Contains("requires .NET Core 3.0 or later", refused.Message);
            Assert.False(File.Exists(path));
#else
            builder.SaveModel(result, path);

            var info = ModelLoader.Inspect(path);
            Assert.Equal(ModelFileHeader.CurrentEnvelopeVersion, info.EnvelopeVersion);
            Assert.Equal("linear-demo", info.Metadata.Name);
            Assert.Equal("1.0.0", info.Metadata.Version);
            Assert.Equal("Apache-2.0", info.Metadata.License);
            Assert.Equal(new[] { "AiDotNet tests" }, info.Metadata.Authors);
            Assert.Equal(new[] { "regression" }, info.Metadata.Tags);
            Assert.Equal("42", info.Metadata.Properties["seed"]);
            Assert.Equal("float64", info.Metadata.ElementType);
            Assert.Equal("AiDotNet", info.Metadata.ProducerName);
            Assert.NotNull(info.PayloadSha256);

            var loaded = builder.LoadModel(path);
            var (testX, _) = CreateLinearDataset(samples: 5, features: 3, seed: 99);
            var predictions = loaded.Predict(testX).ToArray();
            Assert.Equal(5, predictions.Length);
            Assert.All(predictions, p => Assert.False(double.IsNaN(p) || double.IsInfinity(p)));
#endif
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact(Timeout = 30000)]
    public async System.Threading.Tasks.Task ConfigureExport_RejectsAnInvalidSpdxLicense()
    {
        await System.Threading.Tasks.Task.Yield();
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();

        Assert.Throws<ArgumentException>(() => builder.ConfigureExport(new ExportConfig { License = "Apache 2.0" }));
    }

    private static (Matrix<double> x, Vector<double> y) CreateLinearDataset(int samples, int features, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Matrix<double>(samples, features);
        var y = new Vector<double>(samples);
        var weights = new double[features];
        for (int j = 0; j < features; j++) weights[j] = rng.NextDouble() * 2 - 1;

        for (int i = 0; i < samples; i++)
        {
            double sum = 0;
            for (int j = 0; j < features; j++)
            {
                double value = rng.NextDouble() * 10;
                x[i, j] = value;
                sum += value * weights[j];
            }

            y[i] = sum + (rng.NextDouble() - 0.5) * 0.1;
        }

        return (x, y);
    }
}
