using System.Net;
using System.Net.Http;
using AiDotNet.ModelLoading;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.ModelLoading;

public sealed class ModelHubTests
{
    private sealed class Handler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> respond) : HttpMessageHandler
    {
        public Handler(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond) : this((request, _) => respond(request))
        {
        }

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => respond(request, cancellationToken);
    }

    private static HttpResponseMessage Json(string text) => new(HttpStatusCode.OK) { Content = new StringContent(text) };

    private static string ShippedIndex() =>
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "catalog", "v1", "index.json"));

    private const string OneEntry =
        "[{\"modelId\":\"embedded/only\",\"description\":\"offline entry\",\"revision\":\"0123456789abcdef0123456789abcdef01234567\"}]";

    private static ModelHub.Catalog NewCatalog(HttpClient client, Func<DateTimeOffset> now, string? embedded = null)
        => new(client, now, () => embedded ?? ShippedIndex());

    [Fact]
    public async Task BuilderSearchRejectsNullBeforeDownloading()
    {
        Assert.False(typeof(ModelHub).IsVisible);
        Assert.True(typeof(ModelInfo).IsVisible);
        var error = await Assert.ThrowsAsync<ArgumentNullException>(() =>
            AiModelBuilder<float, Tensor<float>, Tensor<float>>.SearchPretrainedModelsAsync(TestNull.Of<string>()));
        Assert.Equal("query", error.ParamName);
    }

    [Fact]
    public async Task BuilderSearchHonorsCallerCancellationBeforeDownloading()
    {
        var token = new CancellationToken(canceled: true);
        var error = await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            AiModelBuilder<float, Tensor<float>, Tensor<float>>.SearchPretrainedModelsAsync("", token));
        Assert.Equal(token, error.CancellationToken);
    }

    [Fact]
    public void ShippedIndexIsEmbeddedInTheLibraryAndValid()
    {
        var embedded = ModelHub.Catalog.Parse(ModelHub.Catalog.LoadEmbeddedIndex());
        var shipped = ModelHub.Catalog.Parse(ShippedIndex());
        Assert.Equal(shipped.Select(m => (m.ModelId, m.Description, m.Revision)), embedded.Select(m => (m.ModelId, m.Description, m.Revision)));
        Assert.Equal(embedded.Length, embedded.Select(m => m.ModelId).Distinct(StringComparer.OrdinalIgnoreCase).Count());
    }

    [Fact]
    public async Task SearchesShippedCatalogByIdAndDescriptionWhileOfflineAfterFirstRequest()
    {
        int requests = 0;
        using var client = new HttpClient(new Handler(request =>
        {
            Assert.Equal(1, ++requests);
            Assert.Equal(HttpMethod.Get, request.Method);
            Assert.Equal(ModelHub.Catalog.IndexUrl, request.RequestUri?.AbsoluteUri);
            return Task.FromResult(Json(ShippedIndex()));
        }));
        var catalog = NewCatalog(client, () => DateTimeOffset.UtcNow);

        var all = (await catalog.SearchAsync("", default)).ToArray();
        Assert.NotEmpty(all);
        var smol = Assert.Single(all, model => model.ModelId == "HuggingFaceTB/SmolLM2-360M");
        Assert.Equal("f8027fd0eaeea54caa13c31d31b9fdc459c38b49", smol.Revision);
        Assert.Contains(smol, await catalog.SearchAsync("smollm2-360m", default));
        Assert.Contains(smol, await catalog.SearchAsync("TEXT GENERATION", default));
        Assert.Empty(await catalog.SearchAsync("no-such-model-or-description", default));
    }

    [Fact]
    public async Task ConcurrentSearchesShareOneDownloadAndRefreshAfterFiveMinutes()
    {
        int requests = 0;
        var now = DateTimeOffset.UtcNow;
        var firstResponse = new TaskCompletionSource<HttpResponseMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var client = new HttpClient(new Handler(_ => Interlocked.Increment(ref requests) == 1
            ? firstResponse.Task : Task.FromResult(Json("[]"))));
        var catalog = NewCatalog(client, () => now);

        var first = catalog.SearchAsync("", default);
        var second = catalog.SearchAsync("", default);
        firstResponse.SetResult(Json(ShippedIndex()));
        Assert.NotEmpty(await first);
        Assert.NotEmpty(await second);
        now = now.AddMinutes(4);
        Assert.NotEmpty(await catalog.SearchAsync("", default));
        Assert.Equal(1, requests);
        now = now.AddMinutes(1);
        Assert.Empty(await catalog.SearchAsync("", default));
        Assert.Equal(2, requests);
    }

    [Fact]
    public async Task FailedOrInvalidDownloadsSearchTheShippedIndexAndRetryAfterAMinute()
    {
        int requests = 0;
        var now = DateTimeOffset.UtcNow;
        using var client = new HttpClient(new Handler(_ => Task.FromResult(++requests switch
        {
            1 => new HttpResponseMessage(HttpStatusCode.ServiceUnavailable),
            2 => Json("[{\"modelId\":\"test/model\",\"description\":\"test\",\"revision\":\"main\"}]"),
            _ => Json(ShippedIndex())
        })));
        var catalog = NewCatalog(client, () => now, embedded: OneEntry);

        Assert.Equal("embedded/only", Assert.Single(await catalog.SearchAsync("", default)).ModelId);
        // Within the fallback lifetime the shipped index answers without another request.
        Assert.Equal("embedded/only", Assert.Single(await catalog.SearchAsync("offline", default)).ModelId);
        Assert.Equal(1, requests);

        now = now.AddMinutes(1);
        Assert.Equal("embedded/only", Assert.Single(await catalog.SearchAsync("", default)).ModelId);
        Assert.Equal(2, requests);

        now = now.AddMinutes(1);
        Assert.Contains(await catalog.SearchAsync("", default), m => m.ModelId == "HuggingFaceTB/SmolLM2-360M");
        Assert.Equal(3, requests);
    }

    [Fact]
    public async Task AFailedRefreshKeepsThePreviouslyDownloadedIndex()
    {
        int requests = 0;
        var now = DateTimeOffset.UtcNow;
        using var client = new HttpClient(new Handler(_ => Task.FromResult(++requests == 1
            ? Json(ShippedIndex()) : new HttpResponseMessage(HttpStatusCode.BadGateway))));
        var catalog = NewCatalog(client, () => now, embedded: OneEntry);

        int published = (await catalog.SearchAsync("", default)).Count;
        now = now.AddMinutes(5);
        Assert.Equal(published, (await catalog.SearchAsync("", default)).Count);
        Assert.Equal(2, requests);
    }

    [Fact]
    public async Task AnUnresponsiveServerTimesOutToTheShippedIndex()
    {
        using var client = new HttpClient(new Handler(async (_, token) =>
        {
            await Task.Delay(Timeout.Infinite, token).ConfigureAwait(false);
            return Json("[]");
        }))
        { Timeout = TimeSpan.FromMilliseconds(200) };
        var catalog = NewCatalog(client, () => DateTimeOffset.UtcNow, embedded: OneEntry);

        var started = DateTime.UtcNow;
        Assert.Equal("embedded/only", Assert.Single(await catalog.SearchAsync("", default)).ModelId);
        Assert.True(DateTime.UtcNow - started < TimeSpan.FromSeconds(30));
        Assert.Equal(TimeSpan.FromSeconds(10), ModelHub.Catalog.RequestTimeout);
    }

    [Fact]
    public async Task CallerCancellationPropagatesInsteadOfFallingBack()
    {
        using var cts = new CancellationTokenSource();
        using var client = new HttpClient(new Handler(async (_, token) =>
        {
            cts.Cancel();
            await Task.Delay(Timeout.Infinite, token).ConfigureAwait(false);
            return Json("[]");
        }));
        var catalog = NewCatalog(client, () => DateTimeOffset.UtcNow, embedded: OneEntry);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => catalog.SearchAsync("", cts.Token));
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => catalog.SearchAsync("", cancelled.Token));
    }
}
