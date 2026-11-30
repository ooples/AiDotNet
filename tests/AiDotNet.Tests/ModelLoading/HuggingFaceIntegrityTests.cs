using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelLoading;

public sealed class HuggingFaceIntegrityTests : IDisposable
{
    private const string Weights = "model.safetensors";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidotnet-hub-" + Guid.NewGuid().ToString("N"));
    private static readonly byte[] Payload = { 1, 2, 3, 4 };

    private static string Hex(byte[] hash) => BitConverter.ToString(hash).Replace("-", "").ToLowerInvariant();

    private static JObject Entry(string name, bool lfs)
    {
        using var sha1 = SHA1.Create();
        var header = Encoding.ASCII.GetBytes("blob 4\0");
        var entry = new JObject { ["type"] = "file", ["path"] = name, ["size"] = Payload.Length,
            ["oid"] = Hex(sha1.ComputeHash(header.Concat(Payload).ToArray())) };
        if (lfs)
        {
            using var sha256 = SHA256.Create();
            entry["lfs"] = new JObject { ["oid"] = Hex(sha256.ComputeHash(Payload)), ["size"] = Payload.Length };
        }
        return entry;
    }

    private sealed class Handler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> send) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token) => send(request, token);
    }

    private HuggingFaceModelLoader<float> Loader(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> send)
        => new(_root, null, false, new Handler(send));

    private static HttpResponseMessage Listing(JObject entry) => new(HttpStatusCode.OK)
    {
        Content = new StringContent(new JArray(entry).ToString(), Encoding.UTF8, "application/json")
    };

    private static HttpResponseMessage Data(byte[] bytes) => new(HttpStatusCode.OK) { Content = new ByteArrayContent(bytes) };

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
