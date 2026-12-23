using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability;
using AiDotNet.LoRA;
using AiDotNet.LoRA.Adapters;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ProgramSynthesis.Serving;
using AiDotNet.RetrievalAugmentedGeneration.Configuration;
using AiDotNet.RetrievalAugmentedGeneration.Generators;
using AiDotNet.RetrievalAugmentedGeneration.Models;
using AiDotNet.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// A saved result keeps its plain settings, names the live parts a file cannot contain, and says so when it is loaded.
/// </summary>
public class SavedResultComponentsTests
{
    [Fact(Timeout = 120000)]
    public async Task A_loaded_result_names_its_missing_parts_until_they_are_attached()
    {
        await Task.Yield();
        var retriever = new OneDocumentRetriever();
        var saved = Builder()
            .ConfigureRetrievalAugmentedGeneration(retriever, new AiDotNet.RetrievalAugmentedGeneration.Rerankers.IdentityReranker<double>(),
                new StubGenerator<double>(), new[] { new UpperCaseProcessor() },
                chunkingStrategy: new AiDotNet.RetrievalAugmentedGeneration.ChunkingStrategies.FixedSizeChunkingStrategy())
            .ConfigureBiasDetector(new DemographicParityBiasDetector<double>())
            .ConfigureFairnessEvaluator(new BasicFairnessEvaluator<double>())
            .Build(Rows());
        Assert.Empty(saved.MissingComponents);
        byte[] file = saved.Serialize();
        Assert.Null(JObject.Parse(Encoding.UTF8.GetString(file))[nameof(saved.ChunkingStrategy)]);

        var (loaded, warning) = Load(file);

        var expected = new[]
        {
            ResultComponent.RagRetriever, ResultComponent.RagReranker, ResultComponent.RagGenerator,
            ResultComponent.QueryProcessors, ResultComponent.ChunkingStrategy, ResultComponent.BiasDetector, ResultComponent.FairnessEvaluator
        };
        Assert.Equal(expected, loaded.MissingComponents);
        Assert.All(expected, part => Assert.Contains(part.ToString(), warning, StringComparison.Ordinal));
        var error = Assert.Throws<InvalidOperationException>(() => loaded.GenerateAnswer("question"));
        Assert.Contains(nameof(ResultComponent.RagRetriever), error.Message, StringComparison.Ordinal);
        Assert.Contains(nameof(loaded.AttachRetrievalAugmentedGeneration), error.Message, StringComparison.Ordinal);

        // Saving the loaded result, or copying it, does not forget what is missing.
        Assert.Equal(expected, Load(loaded.Serialize()).Result.MissingComponents);
        Assert.Equal(expected, ((AiModelResult<double, Matrix<double>, Vector<double>>)loaded.DeepCopy()).MissingComponents);

        loaded.AttachRetrievalAugmentedGeneration();
        Assert.Equal(expected, loaded.MissingComponents);
        loaded.AttachRetrievalAugmentedGeneration(retriever);
        Assert.DoesNotContain(ResultComponent.RagRetriever, loaded.MissingComponents);
        // Without the processors the search would be for another question than before the save.
        Assert.Contains(nameof(ResultComponent.QueryProcessors),
            Assert.Throws<InvalidOperationException>(() => loaded.RetrieveDocuments("question", applyReranking: false)).Message,
            StringComparison.Ordinal);
        loaded.AttachRetrievalAugmentedGeneration(queryProcessors: new[] { new UpperCaseProcessor() });
        loaded.RetrieveDocuments("question", applyReranking: false);
        Assert.Equal("QUESTION", retriever.LastQuery);
        loaded.AttachRetrievalAugmentedGeneration(reranker: new AiDotNet.RetrievalAugmentedGeneration.Rerankers.IdentityReranker<double>(),
            generator: new StubGenerator<double>(),
            chunkingStrategy: new AiDotNet.RetrievalAugmentedGeneration.ChunkingStrategies.FixedSizeChunkingStrategy());
        loaded.AttachBiasDetector(new DemographicParityBiasDetector<double>());
        loaded.AttachFairnessEvaluator(new BasicFairnessEvaluator<double>());
        Assert.Empty(loaded.MissingComponents);
        Assert.Equal(saved.GenerateAnswer("question").Answer, loaded.GenerateAnswer("question").Answer);

        // A file written with the parts attached again loads like the first one, and so does one without any parts.
        Assert.Equal(expected, Load(loaded.Serialize()).Result.MissingComponents);
        var withoutParts = Builder().Build(Rows());
        var (loadedWithoutParts, _) = Load(withoutParts.Serialize());
        Assert.Empty(loadedWithoutParts.MissingComponents);
        Assert.Equal(withoutParts.Predict(Rows()).ToArray(), loadedWithoutParts.Predict(Rows()).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Text_parts_survive_a_copy_and_are_missing_after_loading()
    {
        await Task.Yield();
        var texts = new[] { "red blue", "blue", "red red" };
        // With a tokenizer of the user's, which a file cannot contain.
        var vectorizer = new AiDotNet.Preprocessing.TextVectorizers.CountVectorizer<double>(tokenizer: text => text.Split(' '));
        vectorizer.Fit(texts);
        var embedding = new AiDotNet.RetrievalAugmentedGeneration.Embeddings.StubEmbeddingModel<double>(embeddingDimension: 8);
        var saved = Builder().ConfigureTextVectorizer(vectorizer).ConfigureEmbeddingModel(embedding).Build(Rows());
        double[] before = saved.PredictText(texts).ToArray();

        var copy = (AiModelResult<double, Matrix<double>, Vector<double>>)saved.DeepCopy();
        Assert.Equal(before, copy.PredictText(texts).ToArray());
        Assert.Same(embedding, copy.EmbeddingModel);

        var (loaded, warning) = Load(saved.Serialize());
        var expected = new[] { ResultComponent.TextVectorizer, ResultComponent.EmbeddingModel };
        Assert.Equal(expected, loaded.MissingComponents);
        Assert.All(expected, part => Assert.Contains(part.ToString(), warning, StringComparison.Ordinal));
        var error = Assert.Throws<InvalidOperationException>(() => loaded.PredictText(texts));
        Assert.Contains(nameof(loaded.AttachTextVectorizer), error.Message, StringComparison.Ordinal);

        Assert.Throws<ArgumentException>(() =>
            loaded.AttachTextVectorizer(new AiDotNet.Preprocessing.TextVectorizers.CountVectorizer<double>()));
        loaded.AttachTextVectorizer(vectorizer);
        loaded.AttachEmbeddingModel(embedding);
        Assert.Empty(loaded.MissingComponents);
        Assert.Equal(before, loaded.PredictText(texts).ToArray());
        Assert.Same(embedding, loaded.EmbeddingModel);

        // Without a vectorizer in the first place the message stays the old one.
        Assert.Contains("not trained on text", Assert.Throws<InvalidOperationException>(
            () => Load(Builder().Build(Rows()).Serialize()).Result.PredictText(texts)).Message, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task The_librarys_text_vectorizer_comes_back()
    {
        await Task.Yield();
        var texts = new[] { "red blue", "blue", "red red" };
        var vectorizer = new AiDotNet.Preprocessing.TextVectorizers.TfidfVectorizer<double>();
        vectorizer.Fit(texts);
        var saved = Builder().ConfigureTextVectorizer(vectorizer).Build(Rows());

        var (loaded, _) = Load(saved.Serialize());
        Assert.Empty(loaded.MissingComponents);
        Assert.Equal(saved.PredictText(texts).ToArray(), loaded.PredictText(texts).ToArray());
        // Saving the loaded result keeps it.
        Assert.Equal(saved.PredictText(texts).ToArray(), Load(loaded.Serialize()).Result.PredictText(texts).ToArray());

        // A damaged vectorizer is missing, and the rest of the result still loads.
        var file = JObject.Parse(Encoding.UTF8.GetString(saved.Serialize()));
        var name = file.Descendants().OfType<JProperty>().Single(p => p.Name == "Name" && p.Path.Contains("TextVectorizer"));
        name.Value = "Unknown";
        var (damaged, warning) = Load(Encoding.UTF8.GetBytes(file.ToString()));
        Assert.Equal(new[] { ResultComponent.TextVectorizer }, damaged.MissingComponents);
        Assert.Contains("vectorizer could not be read", warning, StringComparison.Ordinal);
        Assert.Equal(saved.Predict(Rows()).ToArray(), damaged.Predict(Rows()).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task The_librarys_LoRA_configuration_comes_back_and_a_custom_one_is_missing()
    {
        await Task.Yield();
        var layer = new DenseLayer<double>(4);
        layer.Forward(new Tensor<double>(new[] { 1, 3 })); // gives the layer its input size
        var loraPlus = new LoRAPlusAdapter<double>(layer, 2);
        var (loaded, _) = Load(Builder().ConfigureLoRA(new DefaultLoRAConfiguration<double>(6, 12.5, false, loraPlus)).Build(Rows()).Serialize());
        var lora = Assert.IsType<DefaultLoRAConfiguration<double>>(loaded.LoRAConfiguration);
        Assert.Equal((6, 12.5, false, typeof(LoRAPlusAdapter<double>)), (lora.Rank, lora.Alpha, lora.FreezeBaseLayer, lora.AdapterType));
        Assert.Empty(loaded.MissingComponents);

        var custom = new CustomLoRA();
        (loaded, _) = Load(Builder().ConfigureLoRA(custom).Build(Rows()).Serialize());
        Assert.Null(loaded.LoRAConfiguration);
        Assert.Equal(new[] { ResultComponent.LoRAConfiguration }, loaded.MissingComponents);
        loaded.AttachLoRAConfiguration(custom);
        Assert.Same(custom, loaded.LoRAConfiguration);
        Assert.Empty(loaded.MissingComponents);
    }

    /// <summary>Every adapter of the library can be named in a file, so adding one without listing it fails here.</summary>
    [Fact]
    public void Every_LoRA_adapter_has_a_saved_name()
    {
        var adapters = typeof(StandardLoRAAdapter<>).Assembly.GetTypes().Where(type => type is { IsAbstract: false, IsGenericType: true }
            && type.GetGenericArguments().Length == 1 && type.IsPublic
            && type.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(ILoRAAdapter<>))).ToList();
        Assert.NotEmpty(adapters);
        foreach (var adapter in adapters)
        {
            var closed = adapter.MakeGenericType(typeof(double));
            Assert.Equal(closed, LoRAAdapterNames.TypeOf<double>(LoRAAdapterNames.NameOf(closed)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Deployment_settings_come_back_and_what_is_left_out_is_listed()
    {
        await Task.Yield();
        var result = Builder().Build(Rows());
        var telemetry = new TelemetryConfig { SamplingRate = 0.25, ExportEndpoint = "https://monitor.example/in" };
        telemetry.CustomTags["team"] = "search";
        telemetry.CustomTags["ApiKey"] = "left-out-1";
        telemetry.CustomTags["store"] = "Server=db;Password=left-out-2";
        telemetry.CustomTags["TokenCount"] = "128";
        telemetry.CustomTags["animal"] = "monkey with a password-free token";
        var export = new ExportConfig { ModelName = "prices", BatchSize = 4, ModelDescription = "see https://left-out-3@host.example/x" };
        export.Tags.Add("sk-learn");
        var abTesting = new ABTestingConfig { TrafficSplit = { ["v1"] = 0.3, ["v2"] = 0.7 }, Tests = { new ABTest { Name = "first", TreatmentVersion = "v2" } } };
        var bits = new QuantizationConfiguration
        {
            Granularity = QuantizationGranularity.PerGroup,
            SkipLayers = { "head" },
            AWQScaleSearchOptions = [0.5, 1.0],
            CustomLayerParams = { ["dense"] = new LayerQuantizationParams { BitWidth = 4 } },
            CategoryBitWidths = new Dictionary<LayerCategory, int> { [LayerCategory.Dense] = 6 }
        };
        bits.AllocatedLayerBitWidths[3] = 5;
        var leftOut = new HashSet<string>();

        string text = DeploymentSettingsSerializer.Write(DeploymentConfiguration.Create(bits, new CacheConfig { MaxCacheSize = 3 },
            new VersioningConfig { MaxVersionHistory = 9 }, abTesting, telemetry, export, new GpuAccelerationConfig { DeviceIndex = 2 },
            new CompressionConfig { NumClusters = 16 }, new ProfilingConfig { ReservoirSize = 77 }), leftOut);
        var read = DeploymentSettingsSerializer.Read(text) ?? throw new InvalidOperationException("Nothing was read.");

        Assert.DoesNotContain("left-out", text, StringComparison.Ordinal);
        Assert.DoesNotContain("monitor.example", text, StringComparison.Ordinal);
        Assert.Equal(new[] { "Export.ModelDescription", "Telemetry.CustomTags.ApiKey", "Telemetry.CustomTags.store", "Telemetry.ExportEndpoint" },
            leftOut.OrderBy(name => name, StringComparer.Ordinal));
        Assert.Null(read.Telemetry?.ExportEndpoint);
        Assert.Equal(0.25, read.Telemetry?.SamplingRate);
        Assert.Equal(new[] { "team", "TokenCount", "animal" }, read.Telemetry?.CustomTags.Keys);
        Assert.Equal(("prices", 4, "sk-learn"), (read.Export?.ModelName, read.Export?.BatchSize ?? 0, read.Export?.Tags.Single()));
        Assert.Equal(0.7, read.ABTesting?.TrafficSplit["v2"]);
        Assert.Equal("first", read.ABTesting?.Tests.Single().Name);
        Assert.Equal((3, 9, 2, 16, 77), (read.Caching?.MaxCacheSize ?? 0, read.Versioning?.MaxVersionHistory ?? 0,
            read.GpuAcceleration?.DeviceIndex ?? 0, read.Compression?.NumClusters ?? 0, read.Profiling?.ReservoirSize ?? 0));
        var readBits = read.Quantization ?? throw new InvalidOperationException("No bit widths were read.");
        Assert.Equal(QuantizationGranularity.PerGroup, readBits.Granularity);
        Assert.Equal(new[] { "head" }, readBits.SkipLayers);
        Assert.Equal(new[] { 0.5, 1.0 }, readBits.AWQScaleSearchOptions);
        Assert.Equal(4, readBits.CustomLayerParams["dense"].BitWidth);
        Assert.Equal(6, readBits.CategoryBitWidths?[LayerCategory.Dense]);
        Assert.Equal(5, readBits.AllocatedLayerBitWidths[3]);
        // Every other setting is the same; the one that was left out is unset.
        var again = JObject.Parse(DeploymentSettingsSerializer.Write(read, new HashSet<string>()));
        Assert.True((again["Export"] as JObject)?.Remove(nameof(ExportConfig.ModelDescription)));
        Assert.Equal(JObject.Parse(text).ToString(), again.ToString());

        // The same through the builder and a whole file.
        var built = Builder().ConfigureTelemetry(telemetry).ConfigureCaching(new CacheConfig { MaxCacheSize = 3 }).Build(Rows());
        byte[] file = built.Serialize();
        Assert.DoesNotContain("left-out", Encoding.UTF8.GetString(file), StringComparison.Ordinal);
        var (loaded, warning) = Load(file);
        Assert.Equal(3, loaded.DeploymentConfiguration?.Caching?.MaxCacheSize);
        Assert.Contains("Telemetry.ExportEndpoint", warning, StringComparison.Ordinal);
        Assert.Contains("Telemetry.CustomTags.ApiKey", warning, StringComparison.Ordinal);
        Assert.Equal("https://monitor.example/in", built.DeploymentConfiguration?.Telemetry?.ExportEndpoint); // unchanged in memory
    }

    [Fact(Timeout = 120000)]
    public async Task Keys_of_other_settings_never_reach_the_file()
    {
        await Task.Yield();
        const string marker = "left-out-marker";
        var rag = new RAGConfiguration<double>();
        rag.Embedding.ApiKey = marker + "-5";
        var result = Builder()
            .ConfigureProgramSynthesisServing(new ProgramSynthesisServingClientOptions
            {
                BaseAddress = new Uri("http://localhost:1/"),
                ApiKey = marker + "-1",
                BearerToken = marker + "-2"
            })
            .ConfigureSafety(safety =>
            {
                safety.Watermarking.ImageWatermarking = true;
                safety.Watermarking.ImageWatermarkKey = marker + "-3";
                safety.Watermarking.TextKey = marker + "-4";
            })
            .ConfigureRAG(rag)
            .ConfigureExport(new ExportConfig { ModelName = "kept-name" })
            .Build(Rows());

        // The keys are in use, so the file could have contained them.
        Assert.Equal(marker + "-1", result.ProgramSynthesisServingClientOptions?.ApiKey);
        Assert.Equal(marker + "-2", result.ProgramSynthesisServingClientOptions?.BearerToken);
        Assert.Equal(marker + "-3", result.SafetyPipeline?.Config.Watermarking.ImageWatermarkKey);
        Assert.Equal(marker + "-4", result.SafetyPipeline?.Config.Watermarking.TextKey);
        byte[] file = result.Serialize();
        Assert.True(Holds(file, "kept-name"));
        Assert.False(Holds(file, marker));

        // The search looks into encoded and compressed parts, in both text encodings.
        foreach (var encoding in new[] { Encoding.UTF8, Encoding.Unicode })
        {
            using var packed = new MemoryStream();
            using (var gzip = new GZipStream(packed, CompressionMode.Compress, leaveOpen: true))
            {
                var bytes = encoding.GetBytes("a " + marker + " b");
                gzip.Write(bytes, 0, bytes.Length);
            }

            var json = new JObject { ["outer"] = new JArray(Convert.ToBase64String(packed.ToArray())) };
            var nested = new JObject { ["data"] = Convert.ToBase64String(Encoding.UTF8.GetBytes(json.ToString())) };
            Assert.True(Holds(Encoding.UTF8.GetBytes(nested.ToString()), marker));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Unknown_parts_are_listed_as_missing()
    {
        await Task.Yield();
        byte[] file = Edit(Builder().ConfigureLoRA(new DefaultLoRAConfiguration<double>(3)).Build(Rows()).Serialize(), json =>
        {
            var saved = (JObject?)json["SavedComponents"] ?? throw new InvalidOperationException("No entry.");
            saved["Components"] = new JArray("LaterPart", "RagRetriever");
            (saved["LoRA"] ?? throw new InvalidOperationException("No LoRA entry."))["Adapter"] = "LaterAdapter";
        });

        var (loaded, warning) = Load(file);

        Assert.Equal(new[] { ResultComponent.RagRetriever, ResultComponent.LoRAConfiguration }, loaded.MissingComponents);
        Assert.Null(loaded.LoRAConfiguration);
        Assert.Contains("LaterPart", warning, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task An_older_file_says_that_the_parts_were_not_recorded()
    {
        await Task.Yield();
        byte[] file = Edit(Builder().Build(Rows()).Serialize(), json => json.Remove("SavedComponents"));

        var (loaded, warning) = Load(file);

        Assert.Empty(loaded.MissingComponents);
        Assert.Contains("did not record", warning, StringComparison.Ordinal);
        Assert.Contains("does not say", Assert.Throws<InvalidOperationException>(() => loaded.GenerateAnswer("question")).Message, StringComparison.Ordinal);
        Assert.Contains("did not record", Load(loaded.Serialize()).Warning, StringComparison.Ordinal);
        Assert.DoesNotContain("did not record", Load(Builder().Build(Rows()).Serialize()).Warning, StringComparison.Ordinal);
    }

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder() =>
        new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new KMeans<double>(new KMeansOptions<double> { NumClusters = 2, Seed = 1 }));

    private static Matrix<double> Rows()
    {
        var rows = new Matrix<double>(20, 2);
        for (int i = 0; i < rows.Rows; i++)
        {
            rows[i, 0] = i % 2 * 10 + 0.1 * i;
            rows[i, 1] = i % 2 * -5 + 0.05 * i;
        }

        return rows;
    }

    // True when the text is in the bytes, or in anything encoded or compressed inside them.
    private static bool Holds(byte[] bytes, string text, int depth = 0)
    {
        string content = Encoding.UTF8.GetString(bytes);
        if (content.Contains(text) || Encoding.Unicode.GetString(bytes).Contains(text)
            || (bytes.Length > 1 && Encoding.Unicode.GetString(bytes, 1, bytes.Length - 1).Contains(text)))
        {
            return true;
        }

        if (depth == 8) throw new InvalidOperationException("The file is nested more deeply than this search looks.");
        for (int i = 0; i + 2 < bytes.Length; i++)
        {
            if (bytes[i] == 0x1f && bytes[i + 1] == 0x8b && bytes[i + 2] == 8 && Unzip(bytes, i) is { Length: > 0 } unpacked
                && Holds(unpacked, text, depth + 1))
            {
                return true;
            }
        }

        foreach (Match match in Regex.Matches(content, "[A-Za-z0-9+/]{16,}={0,2}"))
        {
            string encoded = match.Value;
            if (encoded.Length % 4 == 0 && Holds(Convert.FromBase64String(encoded), text, depth + 1)) return true;
        }

        return false;
    }

    private static byte[]? Unzip(byte[] bytes, int start)
    {
        try
        {
            using var gzip = new GZipStream(new MemoryStream(bytes, start, bytes.Length - start), CompressionMode.Decompress);
            using var unpacked = new MemoryStream();
            gzip.CopyTo(unpacked);
            return unpacked.ToArray();
        }
        catch (InvalidDataException)
        {
            return null; // these three bytes were not the start of a compressed part
        }
    }

    private static byte[] Edit(byte[] file, Action<JObject> change)
    {
        var json = JObject.Parse(Encoding.UTF8.GetString(file));
        change(json);
        return Encoding.UTF8.GetBytes(json.ToString());
    }

    private static (AiModelResult<double, Matrix<double>, Vector<double>> Result, string Warning) Load(byte[] file)
    {
        using var warnings = new WarningListener();
        Trace.Listeners.Add(warnings);
        try
        {
            var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
            loaded.Deserialize(file);
            return (loaded, warnings.Text);
        }
        finally
        {
            Trace.Listeners.Remove(warnings);
        }
    }

    /// <summary>Collects the warnings of this thread, since other tests load results at the same time.</summary>
    private sealed class WarningListener : TraceListener
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private readonly StringBuilder _text = new();

        internal string Text => _text.ToString();

        public override void Write(string? message) => WriteLine(message);

        public override void WriteLine(string? message)
        {
            if (Environment.CurrentManagedThreadId == _thread) _text.AppendLine(message);
        }
    }

    private sealed class UpperCaseProcessor : IQueryProcessor
    {
        public string ProcessQuery(string query) => query.ToUpperInvariant();
    }

    private sealed class CustomLoRA : ILoRAConfiguration<double>
    {
        public int Rank => 2;
        public double Alpha => 2;
        public bool FreezeBaseLayer => true;
        public ILayer<double> ApplyLoRA(ILayer<double> layer) => layer;
    }

    private sealed class OneDocumentRetriever : IRetriever<double>
    {
        internal string? LastQuery { get; private set; }

        public int DefaultTopK => 1;

        public IEnumerable<Document<double>> Retrieve(string query) => Retrieve(query, DefaultTopK);

        public IEnumerable<Document<double>> Retrieve(string query, int topK) => Retrieve(query, topK, new Dictionary<string, object>());

        public IEnumerable<Document<double>> Retrieve(string query, int topK, Dictionary<string, object> metadataFilters)
        {
            LastQuery = query;
            return new[] { new Document<double> { Id = "1", Content = "the only document" } };
        }

        public Task<IEnumerable<Document<double>>> RetrieveAsync(string query, int topK, Dictionary<string, object>? metadataFilters = null,
            CancellationToken cancellationToken = default) => Task.FromResult(Retrieve(query, topK, metadataFilters ?? new Dictionary<string, object>()));
    }
}
