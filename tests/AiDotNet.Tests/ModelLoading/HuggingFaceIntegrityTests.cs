using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelLoading;

public sealed class HuggingFaceIntegrityTests : IDisposable
{
    private const string Weights = "model.safetensors";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidotnet-hub-" + Guid.NewGuid().ToString("N"));
    private static readonly byte[] Payload = { 1, 2, 3, 4 };

    private static string Hex(byte[] hash) => BitConverter.ToString(hash).Replace("-", "").ToLowerInvariant();

    private static JObject Entry(string name, bool lfs, byte[]? bytes = null)
    {
        bytes ??= Payload;
        using var sha1 = SHA1.Create();
        var header = Encoding.ASCII.GetBytes(FormattableString.Invariant($"blob {bytes.Length}\0"));
        var entry = new JObject { ["type"] = "file", ["path"] = name, ["size"] = bytes.Length,
            ["oid"] = Hex(sha1.ComputeHash(header.Concat(bytes).ToArray())) };
        if (lfs)
        {
            using var sha256 = SHA256.Create();
            entry["lfs"] = new JObject { ["oid"] = Hex(sha256.ComputeHash(bytes)), ["size"] = bytes.Length };
        }
        return entry;
    }

    private sealed class Handler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> send) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token) => send(request, token);
    }

    private HuggingFaceModelLoader<float> Loader(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> send)
        => new(_root, null, false, new Handler(send));

    private static HttpResponseMessage Listing(params JObject[] entries) => new(HttpStatusCode.OK)
    {
        Content = new StringContent(new JArray(entries).ToString(), Encoding.UTF8, "application/json")
    };

    private static HttpResponseMessage Data(byte[] bytes) => new(HttpStatusCode.OK) { Content = new ByteArrayContent(bytes) };

    private const string TokenizerJson = """
        {"model":{"type":"WordPiece","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4,"cat":5}}}
        """;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SeparateHubTokenizerUsesItsOwnRevisionAndTheConfiguredCache(bool local)
    {
        var source = (local ? PretrainedSource.Safetensors(_root) : PretrainedSource.HuggingFace("org/model"))
            .WithRevision("model-only").WithCacheDirectory(_root).WithTokenizer("org/tokenizer");
        var json = Encoding.UTF8.GetBytes(TokenizerJson);
        var config = Encoding.UTF8.GetBytes("{}");
        using var handler = new Handler((request, _) =>
        {
            string path = request.RequestUri!.AbsolutePath;
            Assert.Contains("/org/tokenizer/", path);
            Assert.Contains("/main", path);
            return Task.FromResult(path.Contains("/resolve/")
                ? Data(path.EndsWith("/tokenizer.json", StringComparison.Ordinal) ? json : config)
                : Listing(Entry("tokenizer.json", false, json), Entry("tokenizer_config.json", false, config)));
        });
        Assert.Equal(6, PretrainedFiles.OpenTokenizer(source, handler).VocabularySize);
        Assert.Equal("model-only", source.Revision);
        using var offline = new Handler((_, _) => throw new HttpRequestException("unexpected request"));
        Assert.Equal(6, PretrainedFiles.OpenTokenizer(source, offline).VocabularySize);
    }

    [Theory]
    [InlineData("")]
    [InlineData("_2")]
    public void PipelineChecksItsCachedSiblingTokenizerBeforeRequestingEncoderFiles(string suffix)
    {
        var source = PretrainedSource.HuggingFace("org/pipeline/text_encoder" + suffix)
            .WithRevision("pipeline-v1").WithCacheDirectory(_root);
        var repository = PretrainedSource.HuggingFace("org/pipeline")
            .WithRevision(source.Revision).WithCacheDirectory(_root);
        string directory = new PretrainedFiles(repository).Folder("tokenizer" + suffix).Directory;
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "tokenizer.json"), TokenizerJson);
        File.WriteAllText(Path.Combine(directory, "tokenizer_config.json"), "{}");
        using var offline = new Handler((_, _) => throw new HttpRequestException("unexpected request"));
        Assert.Equal(6, PretrainedFiles.OpenTokenizer(source, offline).VocabularySize);
    }

    [Fact]
    public async Task FromPretrainedDownloadsConvertedPackageAndReusesVerifiedWeights()
    {
        var fixture = Path.Combine(AppContext.BaseDirectory, "ModelLoading", "ReferenceData", "TinyLlama");
        var names = new[] { "model_config.json", "model_weights.bin" };
        var files = names.ToDictionary(name => name, name => File.ReadAllBytes(Path.Combine(fixture, name)));
        var listing = names.Select(name => Entry(name, name == "model_weights.bin", files[name])).ToArray();
        int downloads = 0;
        using var hub = Loader((request, _) =>
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path == "/api/models/test-org/tiny-llama/tree/main") return Task.FromResult(Listing(listing));
            var name = Path.GetFileName(path);
            Assert.Equal("/test-org/tiny-llama/resolve/main/" + name, path);
            downloads++;
            return Task.FromResult(Data(files[name]));
        });

        var tokens = new Tensor<float>(new[] { 1, 3 }, new Vector<float>(new float[] { 1, 2, 3 }));
        var expected = JArray.Parse(File.ReadAllText(Path.Combine(fixture, "pytorch_logits.json"))).ToObject<float[]>()!;
        for (int load = 0; load < 2; load++)
        {
            var model = Assert.IsType<NeuralNetwork<float>>(
                await AiModelBuilder<float, Tensor<float>, Tensor<float>>.FromPretrainedAsync("test-org/tiny-llama", hub));
            foreach (var name in names)
                Assert.Equal(files[name], File.ReadAllBytes(Path.Combine(hub.GetCachePath("test-org/tiny-llama"), name)));
            var actual = model.Predict(tokens).ToArray();
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < actual.Length; i++)
                Assert.InRange(Math.Abs(expected[i] - actual[i]), 0f, 0.00001f);
            Assert.Equal(2, downloads);
        }
    }

    [Theory]
    [InlineData(true, Weights)]
    [InlineData(false, "config.json")]
    public async Task BulkDownloadRepairsLegacyCacheThenDirectCacheWorksOffline(bool lfs, string name)
    {
        int metadata = 0, downloads = 0;
        using var loader = Loader((request, _) =>
        {
            if (request.RequestUri!.AbsolutePath.Contains("/tree/"))
            {
                metadata++;
                return Task.FromResult(Listing(Entry(name, lfs)));
            }
            downloads++;
            return Task.FromResult(Data(Payload));
        });

        var dir = Directory.CreateDirectory(loader.GetCachePath("org/model")).FullName;
        var local = Path.Combine(dir, name);
        File.WriteAllBytes(local, new byte[Payload.Length]);
        var files = await loader.DownloadModelAsync("org/model");
        Assert.Equal(local, files[name]);
        Assert.Equal(Payload, File.ReadAllBytes(local));
        Assert.Equal(1, downloads);
        Assert.Equal(1, metadata);
        using var offline = Loader((_, _) => throw new InvalidOperationException("Unexpected HTTP request"));
        Assert.Equal(local, await offline.DownloadFileAsync("org/model", "main", name));
        File.WriteAllBytes(local, new byte[Payload.Length]);
        using var repair = Loader((request, _) => Task.FromResult(request.Method == HttpMethod.Post
            ? Listing(Entry(name, lfs)) : Data(Payload)));
        Assert.Equal(local, await repair.DownloadFileAsync("org/model", "main", name));
        Assert.Equal(Payload, File.ReadAllBytes(local));
    }

    [Fact]
    public void PretrainedFiles_CachesAFolderForOfflineUse_AndNamesWhatItCannotFetch()
    {
        var config = Encoding.UTF8.GetBytes("{\"hidden_size\": 8}");
        var source = PretrainedSource.HuggingFace("org/pipeline").WithCacheDirectory(_root);
        var online = new PretrainedFiles(source, handler: new Handler((request, _) => Task.FromResult(
            request.RequestUri is { } uri && uri.AbsolutePath.Contains("/resolve/")
                ? Data(config) : Listing(Entry("unet/config.json", false, config))))).Folder("unet");
        Assert.Equal(8, (int?)online.ReadConfig()["hidden_size"]);
        // The hub lists the folder without weights.
        Assert.Throws<FileNotFoundException>(() => online.OpenWeights(PretrainedFiles.DiffusersWeights, _ => true));

        var offline = new PretrainedFiles(source, handler: new Handler((_, _) => throw new HttpRequestException("no network"))).Folder("unet");
        Assert.Equal(8, (int?)offline.ReadConfig()["hidden_size"]);
        var error = Assert.Throws<InvalidOperationException>(() => offline.OpenWeights(PretrainedFiles.DiffusersWeights, _ => true));
        Assert.Contains("org/pipeline/unet", error.Message);
        Assert.Contains(offline.Directory, error.Message);
        Assert.Contains("no network", error.Message);
    }

    [Fact]
    public void PretrainedFiles_RefusesContentThatDoesNotMatchTheHubsDigest()
    {
        var files = new PretrainedFiles(PretrainedSource.HuggingFace("org/model").WithCacheDirectory(_root), handler: new Handler((request, _) =>
            Task.FromResult(request.RequestUri is { } uri && uri.AbsolutePath.Contains("/resolve/")
                ? Data(new byte[Payload.Length]) : Listing(Entry(Weights, true)))));
        Assert.Throws<InvalidDataException>(() => files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true));
        Assert.False(File.Exists(Path.Combine(files.Directory, Weights)));
    }

    [Fact]
    public async Task InvalidResponseDoesNotReplacePriorBytesOrLeaveTemporaryFiles()
    {
        using var loader = Loader((request, _) => Task.FromResult(request.Method == HttpMethod.Post
            ? Listing(Entry(Weights, true)) : Data(new byte[Payload.Length])));
        var dir = Directory.CreateDirectory(loader.GetCachePath("org/model")).FullName;
        var local = Path.Combine(dir, Weights);
        var prior = new byte[] { 4, 3, 2, 1 };
        File.WriteAllBytes(local, prior);
        await Assert.ThrowsAsync<InvalidDataException>(() => loader.DownloadFileAsync("org/model", "main", Weights));
        Assert.Equal(prior, File.ReadAllBytes(local));
        Assert.Empty(Directory.GetFiles(_root, "*.tmp", SearchOption.AllDirectories));
    }

    [Fact]
    public async Task RejectsMissingLfsDigestBeforeDownloadingContent()
    {
        var entry = Entry(Weights, true);
        ((JObject)entry["lfs"]!).Remove("oid");
        using var loader = Loader((request, _) =>
        {
            Assert.Equal(HttpMethod.Post, request.Method);
            return Task.FromResult(Listing(entry));
        });
        await Assert.ThrowsAsync<InvalidDataException>(() => loader.DownloadFileAsync("org/model", "main", Weights));
        Assert.False(loader.IsCached("org/model", Weights));
    }

    [Fact]
    public async Task ConcurrentDownloadsPublishCompleteContents()
    {
        var both = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        int downloads = 0;
        async Task<HttpResponseMessage> Send(HttpRequestMessage request, CancellationToken token)
        {
            if (request.Method == HttpMethod.Post) return Listing(Entry(Weights, true));
            if (Interlocked.Increment(ref downloads) == 2) both.TrySetResult(true);
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(10));
            using var registration = timeout.Token.Register(() => both.TrySetCanceled());
            await both.Task;
            return Data(Payload);
        }
        using var first = Loader(Send);
        using var second = Loader(Send);
        var paths = await Task.WhenAll(first.DownloadFileAsync("org/model", "main", Weights),
            second.DownloadFileAsync("org/model", "main", Weights));
        Assert.Equal(paths[0], paths[1]);
        Assert.Equal(Payload, File.ReadAllBytes(paths[0]));
        Assert.Empty(Directory.GetFiles(_root, "*.tmp", SearchOption.AllDirectories));
    }

    [Fact]
    public async Task CancellationDuringDownloadLeavesNoPublishedFile()
    {
        using var cancellation = new CancellationTokenSource();
        using var loader = Loader((request, _) =>
        {
            if (request.Method == HttpMethod.Post) return Task.FromResult(Listing(Entry(Weights, true)));
            cancellation.Cancel();
            return Task.FromResult(Data(Payload));
        });
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => loader.DownloadFileAsync("org/model", "main", Weights, cancellation.Token));
        Assert.False(loader.IsCached("org/model", Weights));
        Assert.Empty(Directory.GetFiles(_root, "*.tmp", SearchOption.AllDirectories));
    }

    [Fact]
    public void LoadingHubWeightsUsesOnlyTheVerifiedFileList()
    {
        Directory.CreateDirectory(_root);
        string index = Path.Combine(_root, "model.safetensors.index.json");
        File.WriteAllText(index, new JObject { ["weight_map"] = new JObject { ["weight"] = Weights } }.ToString());
        File.WriteAllBytes(Path.Combine(_root, Weights), Payload);

        var verified = new Dictionary<string, string>();
        Assert.Throws<FileNotFoundException>(() => ShardedSafetensorsSource.Open(_root, verified));
        verified["model.safetensors.index.json"] = index;
        var error = Assert.Throws<InvalidDataException>(() => ShardedSafetensorsSource.Open(_root, verified));
        Assert.Contains("outside the verified hub listing", error.Message);
    }

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }
}
