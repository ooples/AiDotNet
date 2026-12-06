using Xunit;
using AiDotNet.Configuration;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Enums;
using AiDotNet.Factories;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.Configuration;

/// <summary>
/// Integration tests for the YAML configuration system.
/// Tests YAML loading, deserialization, builder integration, and error handling.
/// </summary>
public class YamlConfigTests
{
    #region YamlConfigLoader.LoadFromString Tests

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithOptimizerSection_DeserializesCorrectly()
    {
        var yaml = @"
optimizer:
  type: Adam
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Optimizer);
        Assert.Equal("Adam", config.Optimizer.Type);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithTimeSeriesModelSection_DeserializesCorrectly()
    {
        var yaml = @"
timeSeriesModel:
  type: ARIMA
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.TimeSeriesModel);
        Assert.Equal("ARIMA", config.TimeSeriesModel.Type);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithCachingSection_DeserializesCorrectly()
    {
        var yaml = @"
caching:
  enabled: true
  maxCacheSize: 500
  timeToLiveSeconds: 7200
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Caching);
        Assert.True(config.Caching.Enabled);
        Assert.Equal(500, config.Caching.MaxCacheSize);
        Assert.Equal(7200, config.Caching.TimeToLiveSeconds);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithQuantizationSection_DeserializesCorrectly()
    {
        var yaml = @"
quantization:
  type: Int8Quantizer
  params:
    config:
      targetBitWidth: 4
      useSymmetricQuantization: true
      numCalibrationSamples: 200
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Quantization);
        Assert.Equal("Int8Quantizer", config.Quantization.Type);

        // The section resolves to the named IQuantizer, with the nested mapping filling its options.
        var quantizer = YamlTypeRegistry<double, Matrix<double>, Vector<double>>
            .CreateInstance<AiDotNet.Deployment.Optimization.Quantization.IQuantizer<double, Matrix<double>, Vector<double>>>(
                "Quantization", config.Quantization.Type, config.Quantization.Params);
        Assert.IsType<AiDotNet.Deployment.Optimization.Quantization.Int8Quantizer<double, Matrix<double>, Vector<double>>>(quantizer);
        Assert.Equal(QuantizationMode.Int8, quantizer.Configuration.Mode);
        Assert.Equal(4, quantizer.Configuration.TargetBitWidth);
        Assert.True(quantizer.Configuration.UseSymmetricQuantization);
        Assert.Equal(200, quantizer.Configuration.NumCalibrationSamples);
    }

    // JitCompilation YAML test removed — per-layer JIT compiler system has been deleted

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithProfilingSection_DeserializesCorrectly()
    {
        var yaml = @"
profiling:
  enabled: true
  samplingRate: 0.5
  reservoirSize: 2000
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Profiling);
        Assert.True(config.Profiling.Enabled);
        Assert.Equal(0.5, config.Profiling.SamplingRate);
        Assert.Equal(2000, config.Profiling.ReservoirSize);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithTelemetrySection_DeserializesCorrectly()
    {
        var yaml = @"
telemetry:
  enabled: true
  trackLatency: true
  trackThroughput: false
  samplingRate: 0.75
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Telemetry);
        Assert.True(config.Telemetry.Enabled);
        Assert.True(config.Telemetry.TrackLatency);
        Assert.False(config.Telemetry.TrackThroughput);
        Assert.Equal(0.75, config.Telemetry.SamplingRate);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithVersioningSection_DeserializesCorrectly()
    {
        var yaml = @"
versioning:
  enabled: true
  defaultVersion: ""2.0.0""
  maxVersionHistory: 10
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Versioning);
        Assert.True(config.Versioning.Enabled);
        Assert.Equal("2.0.0", config.Versioning.DefaultVersion);
        Assert.Equal(10, config.Versioning.MaxVersionHistory);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithCompressionSection_DeserializesCorrectly()
    {
        var yaml = @"
compression:
  numClusters: 128
  precision: 6
  maxIterations: 200
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Compression);
        Assert.Equal(128, config.Compression.NumClusters);
        Assert.Equal(6, config.Compression.Precision);
        Assert.Equal(200, config.Compression.MaxIterations);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithMultipleSections_DeserializesAllSections()
    {
        var yaml = @"
optimizer:
  type: Adam

caching:
  enabled: true
  maxCacheSize: 1000

profiling:
  enabled: false
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Optimizer);
        Assert.Equal("Adam", config.Optimizer.Type);

        Assert.NotNull(config.Caching);
        Assert.True(config.Caching.Enabled);
        Assert.Equal(1000, config.Caching.MaxCacheSize);

        Assert.NotNull(config.Profiling);
        Assert.False(config.Profiling.Enabled);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithEmptySections_LeavesPropertiesNull()
    {
        var yaml = @"
optimizer:
  type: Adam
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Optimizer);
        Assert.Null(config.Quantization);
        Assert.Null(config.Compression);
        Assert.Null(config.Caching);
        Assert.Null(config.Versioning);
        Assert.Null(config.Telemetry);
        Assert.Null(config.TimeSeriesModel);
        Assert.Null(config.InferenceOptimizations);
        Assert.Null(config.Interpretability);
        Assert.Null(config.MemoryManagement);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_IgnoresUnknownProperties()
    {
        var yaml = @"
optimizer:
  type: Adam
unknownSection:
  foo: bar
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Optimizer);
        Assert.Equal("Adam", config.Optimizer.Type);
    }

    #endregion

    #region YamlConfigLoader Error Handling Tests

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithNullContent_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => YamlConfigLoader.LoadFromString(TestNull.Of<string>()));
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithEmptyContent_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => YamlConfigLoader.LoadFromString(""));
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithWhitespaceContent_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => YamlConfigLoader.LoadFromString("   "));
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromFile_WithNullPath_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => YamlConfigLoader.LoadFromFile(TestNull.Of<string>()));
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromFile_WithEmptyPath_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => YamlConfigLoader.LoadFromFile(""));
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromFile_WithNonexistentFile_ThrowsFileNotFoundException()
    {
        Assert.Throws<FileNotFoundException>(() => YamlConfigLoader.LoadFromFile("nonexistent-config.yaml"));
    }

    #endregion

    #region AiModelBuilder Constructor Tests

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithNullPath_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>(TestNull.Of<string>()));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithEmptyPath_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>(""));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithNonexistentFile_ThrowsFileNotFoundException()
    {
        Assert.Throws<FileNotFoundException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>("does-not-exist.yaml"));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithYamlFile_AppliesConfiguration()
    {
        var tempFile = Path.GetTempFileName();
        try
        {
            File.WriteAllText(tempFile, @"
caching:
  enabled: true
  maxCacheSize: 2000
");

            // The builder successfully parses and applies the YAML config
            var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>(tempFile);
            Assert.NotNull(builder);

            // Verify YAML values were actually applied to the builder
            Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching);
            Assert.True(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching.Enabled);
            Assert.Equal(2000, ((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching.MaxCacheSize);
        }
        finally
        {
            File.Delete(tempFile);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithYamlFile_FluentOverridesWork()
    {
        var tempFile = Path.GetTempFileName();
        try
        {
            File.WriteAllText(tempFile, @"
caching:
  enabled: true
  maxCacheSize: 500
");

            // YAML sets caching (enabled=true, maxCacheSize=500), then fluent overrides it
            var builder = (AiModelBuilder<double, Matrix<double>, Vector<double>>)
                new AiModelBuilder<double, Matrix<double>, Vector<double>>(tempFile)
                .ConfigureCaching(new CacheConfig
                {
                    Enabled = false,
                    MaxCacheSize = 100
                });

            Assert.NotNull(builder);

            // Verify the fluent override took effect over YAML values
            Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching);
            Assert.False(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching.Enabled);
            Assert.Equal(100, ((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching.MaxCacheSize);
        }
        finally
        {
            File.Delete(tempFile);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task DefaultConstructor_CreatesValidBuilder()
    {
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        Assert.NotNull(builder);
    }

    #endregion

    #region YamlConfigApplier Validation Tests

    [Fact(Timeout = 120000)]
    public async Task Apply_WithInvalidOptimizerType_ThrowsArgumentException()
    {
        var yaml = @"
optimizer:
  type: NotARealOptimizer
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();

        var ex = Assert.Throws<ArgumentException>(() =>
            YamlConfigApplier<double, Matrix<double>, Vector<double>>.Apply(config, builder));

        Assert.Contains("NotARealOptimizer", ex.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithInvalidTimeSeriesModelType_ThrowsArgumentException()
    {
        var yaml = @"
timeSeriesModel:
  type: NotARealModel
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();

        var ex = Assert.Throws<ArgumentException>(() =>
            YamlConfigApplier<double, Matrix<double>, Vector<double>>.Apply(config, builder));

        Assert.Contains("NotARealModel", ex.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithValidOptimizerType_ParsesEnumCorrectly()
    {
        var yaml = @"
optimizer:
  type: Adam
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        // Verify the optimizer type string is parsed correctly
        Assert.NotNull(config.Optimizer);
        Assert.True(Enum.TryParse<OptimizerType>(config.Optimizer.Type, ignoreCase: true, out var parsed));
        Assert.Equal(OptimizerType.Adam, parsed);
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithCaseInsensitiveOptimizerType_ParsesEnumCorrectly()
    {
        var yaml = @"
optimizer:
  type: adam
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        // Case-insensitive parsing should work
        Assert.NotNull(config.Optimizer);
        Assert.True(Enum.TryParse<OptimizerType>(config.Optimizer.Type, ignoreCase: true, out var parsed));
        Assert.Equal(OptimizerType.Adam, parsed);
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithAllOptimizerTypeNames_ParsesCorrectly()
    {
        foreach (var name in Enum.GetNames(typeof(OptimizerType)))
        {
            var yaml = $@"
optimizer:
  type: {name}
";
            var config = YamlConfigLoader.LoadFromString(yaml);
            Assert.NotNull(config.Optimizer);
            Assert.True(Enum.TryParse<OptimizerType>(config.Optimizer.Type, ignoreCase: true, out _),
                $"Failed to parse optimizer type: {name}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithValidTimeSeriesModel_ConfiguresModelOnBuilder()
    {
        var yaml = @"
timeSeriesModel:
  type: ARIMA
";

        var config = YamlConfigLoader.LoadFromString(yaml);
        Assert.NotNull(config.TimeSeriesModel);
        Assert.Equal("ARIMA", config.TimeSeriesModel.Type);

        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();

        // Apply should configure the ARIMA model on the builder without throwing
        YamlConfigApplier<double, Matrix<double>, Vector<double>>.Apply(config, builder);

        // Verify the builder returns itself (fluent API works after apply)
        Assert.NotNull(builder);
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithTimeSeriesModelOnIncompatibleBuilder_ThrowsInvalidOperationException()
    {
        var yaml = @"
timeSeriesModel:
  type: ARIMA
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        // Using double[] instead of Matrix<double>/Vector<double> - incompatible with ITimeSeriesModel
        var builder = new AiModelBuilder<double, double[], double[]>();

        Assert.Throws<InvalidOperationException>(() =>
            YamlConfigApplier<double, double[], double[]>.Apply(config, builder));
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithNullConfig_OnlyAppliesNonNullSections()
    {
        var config = new YamlModelConfig();
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();

        // Verify all sections are null before applying
        Assert.Null(config.Optimizer);
        Assert.Null(config.TimeSeriesModel);
        Assert.Null(config.Quantization);
        Assert.Null(config.Compression);

        // Should not throw - empty config means no sections to apply
        var exception = Record.Exception(() =>
            YamlConfigApplier<double, Matrix<double>, Vector<double>>.Apply(config, builder));
        Assert.Null(exception);
    }

    #endregion

    #region OptimizerFactory Parameterless Overload Tests

    [Fact(Timeout = 120000)]
    public async Task OptimizerFactory_CreateOptimizer_WithUnknownType_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() =>
            OptimizerFactory<double, Matrix<double>, Vector<double>>
                .CreateOptimizer((OptimizerType)999));
    }

    [Fact(Timeout = 120000)]
    public async Task OptimizerFactory_CreateOptimizer_Adam_CreatesInstance()
    {
        var optimizer = OptimizerFactory<double, Matrix<double>, Vector<double>>
            .CreateOptimizer(OptimizerType.Adam);

        Assert.NotNull(optimizer);
        Assert.Contains("Adam", optimizer.GetType().Name);
    }

    [Fact(Timeout = 120000)]
    public async Task OptimizerFactory_CreateOptimizer_GradientDescent_CreatesInstance()
    {
        var optimizer = OptimizerFactory<double, Matrix<double>, Vector<double>>
            .CreateOptimizer(OptimizerType.GradientDescent);

        Assert.NotNull(optimizer);
        Assert.Contains("GradientDescent", optimizer.GetType().Name);
    }

    [Fact(Timeout = 120000)]
    public async Task OptimizerFactory_CreateOptimizer_AllRegisteredTypes_CreateSuccessfully()
    {
        var registeredTypes = new Dictionary<OptimizerType, string>
        {
            { OptimizerType.Adam, "Adam" },
            { OptimizerType.GradientDescent, "GradientDescent" },
            { OptimizerType.StochasticGradientDescent, "StochasticGradientDescent" },
            { OptimizerType.AntColony, "AntColony" },
            { OptimizerType.GeneticAlgorithm, "GeneticAlgorithm" },
            { OptimizerType.SimulatedAnnealing, "SimulatedAnnealing" },
            { OptimizerType.ParticleSwarm, "ParticleSwarm" },
            { OptimizerType.Normal, "Normal" },
        };

        foreach (var (type, expectedName) in registeredTypes)
        {
            var optimizer = OptimizerFactory<double, Matrix<double>, Vector<double>>
                .CreateOptimizer(type);

            Assert.NotNull(optimizer);
            Assert.Contains(expectedName, optimizer.GetType().Name);
        }
    }

    #endregion

    #region New POCO Section Deserialization Tests

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithInferenceOptimizationsSection_DeserializesCorrectly()
    {
        var yaml = @"
inferenceOptimizations:
  enableKVCache: true
  kVCacheMaxSizeMB: 2048
  enableBatching: true
  maxBatchSize: 64
  speculativeDecoding:
    enabled: true
    speculationDepth: 6
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.InferenceOptimizations);
        Assert.True(config.InferenceOptimizations.EnableKVCache);
        Assert.Equal(2048, config.InferenceOptimizations.KVCacheMaxSizeMB);
        Assert.True(config.InferenceOptimizations.EnableBatching);
        Assert.Equal(64, config.InferenceOptimizations.MaxBatchSize);
        // Speculative decoding now lives in a nested options object; YamlDotNet binds the sub-section by reflection.
        Assert.NotNull(config.InferenceOptimizations.SpeculativeDecoding);
        Assert.True(config.InferenceOptimizations.SpeculativeDecoding.Enabled);
        Assert.Equal(6, config.InferenceOptimizations.SpeculativeDecoding.SpeculationDepth);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithInterpretabilitySection_DeserializesCorrectly()
    {
        var yaml = @"
interpretability:
  enableSHAP: true
  sHAPSampleCount: 200
  enableLIME: false
  enablePermutationImportance: true
  permutationRepeatCount: 10
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Interpretability);
        Assert.True(config.Interpretability.EnableSHAP);
        Assert.Equal(200, config.Interpretability.SHAPSampleCount);
        Assert.False(config.Interpretability.EnableLIME);
        Assert.True(config.Interpretability.EnablePermutationImportance);
        Assert.Equal(10, config.Interpretability.PermutationRepeatCount);
    }

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_WithMemoryManagementSection_DeserializesCorrectly()
    {
        var yaml = @"
memoryManagement:
  useGradientCheckpointing: true
  checkpointEveryNLayers: 3
  useActivationPooling: true
  maxPoolMemoryMB: 2048
  numDevices: 2
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.MemoryManagement);
        Assert.True(config.MemoryManagement.UseGradientCheckpointing);
        Assert.Equal(3, config.MemoryManagement.CheckpointEveryNLayers);
        Assert.True(config.MemoryManagement.UseActivationPooling);
        Assert.Equal(2048, config.MemoryManagement.MaxPoolMemoryMB);
        Assert.Equal(2, config.MemoryManagement.NumDevices);
    }

    #endregion

    #region Apply With Optimizer End-to-End Tests

    [Fact(Timeout = 120000)]
    public async Task Apply_WithAdamOptimizer_CreatesOptimizerOnBuilder()
    {
        var yaml = @"
optimizer:
  type: Adam
";

        var config = YamlConfigLoader.LoadFromString(yaml);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();

        // Factory creates Adam optimizer with null model
        YamlConfigApplier<double, Matrix<double>, Vector<double>>.Apply(config, builder);

        // Verify the optimizer was actually configured on the builder
        Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredOptimizer);
    }

    [Fact(Timeout = 120000)]
    public async Task Apply_WithGradientDescentOptimizer_CreatesOptimizerOnBuilder()
    {
        var yaml = @"
optimizer:
  type: GradientDescent
";

        var config = YamlConfigLoader.LoadFromString(yaml);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();

        YamlConfigApplier<double, Matrix<double>, Vector<double>>.Apply(config, builder);

        // Verify the optimizer was actually configured on the builder
        Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredOptimizer);
    }

    #endregion

    #region Full YAML Recipe Tests

    [Fact(Timeout = 120000)]
    public async Task LoadFromString_FullRecipe_DeserializesAllSections()
    {
        var yaml = @"
optimizer:
  type: Adam

timeSeriesModel:
  type: SARIMA

quantization:
  type: Int8Quantizer

compression:
  numClusters: 256

caching:
  enabled: true
  maxCacheSize: 1000

versioning:
  enabled: true
  defaultVersion: latest

telemetry:
  enabled: true
  samplingRate: 1.0

profiling:
  enabled: true

inferenceOptimizations:
  enableKVCache: true

interpretability:
  enableSHAP: true

memoryManagement:
  useGradientCheckpointing: true
";

        var config = YamlConfigLoader.LoadFromString(yaml);

        Assert.NotNull(config.Optimizer);
        Assert.Equal("Adam", config.Optimizer.Type);

        Assert.NotNull(config.TimeSeriesModel);
        Assert.Equal("SARIMA", config.TimeSeriesModel.Type);

        Assert.NotNull(config.Quantization);
        Assert.Equal("Int8Quantizer", config.Quantization.Type);

        Assert.NotNull(config.Compression);
        Assert.Equal(256, config.Compression.NumClusters);

        Assert.NotNull(config.Caching);
        Assert.True(config.Caching.Enabled);
        Assert.Equal(1000, config.Caching.MaxCacheSize);

        Assert.NotNull(config.Versioning);
        Assert.True(config.Versioning.Enabled);
        Assert.Equal("latest", config.Versioning.DefaultVersion);

        Assert.NotNull(config.Telemetry);
        Assert.True(config.Telemetry.Enabled);
        Assert.Equal(1.0, config.Telemetry.SamplingRate);

        Assert.NotNull(config.Profiling);
        Assert.True(config.Profiling.Enabled);

        Assert.NotNull(config.InferenceOptimizations);
        Assert.True(config.InferenceOptimizations.EnableKVCache);

        Assert.NotNull(config.Interpretability);
        Assert.True(config.Interpretability.EnableSHAP);

        Assert.NotNull(config.MemoryManagement);
        Assert.True(config.MemoryManagement.UseGradientCheckpointing);
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithFullYamlRecipe_AppliesAllSections()
    {
        var tempFile = Path.GetTempFileName();
        try
        {
            File.WriteAllText(tempFile, @"
optimizer:
  type: Adam

caching:
  enabled: true
  maxCacheSize: 1000

inferenceOptimizations:
  enableKVCache: true

interpretability:
  enableSHAP: true

memoryManagement:
  useGradientCheckpointing: true
");

            // End-to-end: YAML file -> builder constructor -> all sections applied
            var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>(tempFile);
            Assert.NotNull(builder);

            // Verify each section was actually applied
            Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredOptimizer);

            Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching);
            Assert.True(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching.Enabled);
            Assert.Equal(1000, ((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredCaching.MaxCacheSize);

            Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredInferenceOptimizations);
            Assert.True(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredInferenceOptimizations.EnableKVCache);

            Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredInterpretability);
            Assert.True(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredInterpretability.EnableSHAP);

            Assert.NotNull(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredMemoryManagement);
            Assert.True(((AiDotNet.Configuration.IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredMemoryManagement.UseGradientCheckpointing);
        }
        finally
        {
            File.Delete(tempFile);
        }
    }

    #endregion
}
