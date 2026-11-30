using System.Net;
using System.Net.Http;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.ModelLoading;

public sealed class ModelHubTests
{
    private sealed class Handler(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => respond(request);
    }

    private static HttpResponseMessage Json(string text) => new(HttpStatusCode.OK) { Content = new StringContent(text) };

    private static string ShippedIndex() =>
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "catalog", "v1", "index.json"));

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
    public async Task SearchesShippedCatalogByIdAndDescriptionWhileOfflineAfterFirstRequest()
    {
        int requests = 0;
        using var client = new HttpClient(new Handler(request =>
        {
            Assert.Equal(1, ++requests);
            Assert.Equal(HttpMethod.Get, request.Method);
            Assert.Equal("https://raw.githubusercontent.com/ooples/AiDotNet/master/catalog/v1/index.json", request.RequestUri?.AbsoluteUri);
            return Task.FromResult(Json(ShippedIndex()));
        }));
        var catalog = new ModelHub.Catalog(client, () => DateTimeOffset.UtcNow);

        var all = (await catalog.SearchAsync("")).ToArray();
        Assert.NotEmpty(all);
        Assert.Equal(all.Length, all.Select(model => model.ModelId).Distinct(StringComparer.OrdinalIgnoreCase).Count());
        var smol = Assert.Single(all, model => model.ModelId == "HuggingFaceTB/SmolLM2-360M");
        Assert.Equal("f8027fd0eaeea54caa13c31d31b9fdc459c38b49", smol.Revision);
        Assert.Contains(smol, await catalog.SearchAsync("smollm2-360m"));
        Assert.Contains(smol, await catalog.SearchAsync("TEXT GENERATION"));
        Assert.Empty(await catalog.SearchAsync("no-such-model-or-description"));
    }

    [Fact]
    public async Task ConcurrentSearchesShareOneDownloadAndRefreshAfterFiveMinutes()
    {
        int requests = 0;
        var now = DateTimeOffset.UtcNow;
        var firstResponse = new TaskCompletionSource<HttpResponseMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var client = new HttpClient(new Handler(_ => Interlocked.Increment(ref requests) == 1
            ? firstResponse.Task : Task.FromResult(Json("[]"))));
        var catalog = new ModelHub.Catalog(client, () => now);

        var first = catalog.SearchAsync("");
        var second = catalog.SearchAsync("");
        firstResponse.SetResult(Json(ShippedIndex()));
        Assert.NotEmpty(await first);
        Assert.NotEmpty(await second);
        now = now.AddMinutes(4);
        Assert.NotEmpty(await catalog.SearchAsync(""));
        Assert.Equal(1, requests);
        now = now.AddMinutes(1);
        Assert.Empty(await catalog.SearchAsync(""));
        Assert.Equal(2, requests);
    }

    [Fact]
    public async Task FailedDownloadsAndInvalidRevisionsCanBeRetried()
    {
        int requests = 0;
        using var client = new HttpClient(new Handler(_ => Task.FromResult(++requests switch
        {
            1 => new HttpResponseMessage(HttpStatusCode.ServiceUnavailable),
            2 => Json("[{\"modelId\":\"test/model\",\"description\":\"test\",\"revision\":\"main\"}]"),
            _ => Json(ShippedIndex())
        })));
        var catalog = new ModelHub.Catalog(client, () => DateTimeOffset.UtcNow);
        await Assert.ThrowsAsync<HttpRequestException>(() => catalog.SearchAsync(""));
        await Assert.ThrowsAsync<JsonSerializationException>(() => catalog.SearchAsync(""));
        Assert.NotEmpty(await catalog.SearchAsync(""));
        Assert.Equal(3, requests);
    }
}
