using System.Net.Http;
using Newtonsoft.Json;

namespace AiDotNet.ModelLoading;

/// <summary>Discovers pretrained checkpoints in the versioned AiDotNet model catalog.</summary>
/// <remarks>
/// <para>The catalog lists Hugging Face checkpoints whose weights were checked against PyTorch, each pinned to an exact
/// repository commit. Pass an entry's <see cref="ModelInfo.ModelId"/> and <see cref="ModelInfo.Revision"/> to
/// <see cref="Pretrained.PretrainedSource.HuggingFace"/> and <see cref="Pretrained.PretrainedSource.WithRevision"/>.</para>
/// <para>Searches read the published index (refreshed every five minutes); when it cannot be reached in time, they use
/// the index shipped with this library, so search also works offline.</para>
/// </remarks>
public static class ModelHub
{
    private static readonly Catalog Shared = new(
        new HttpClient { Timeout = Catalog.RequestTimeout }, () => DateTimeOffset.UtcNow, Catalog.LoadEmbeddedIndex);

    /// <summary>Finds checkpoints whose model ID or description contains the query, ignoring case.</summary>
    /// <param name="query">Text to find. An empty string returns the entire catalog.</param>
    /// <param name="cancellationToken">Cancels the search.</param>
    /// <returns>Matching checkpoints in catalog order, each with an immutable Hugging Face revision.</returns>
    public static Task<IReadOnlyList<ModelInfo>> SearchAsync(string query, CancellationToken cancellationToken = default)
        => Shared.SearchAsync(query, cancellationToken);

    internal sealed class Catalog
    {
        internal const string IndexUrl = "https://raw.githubusercontent.com/ooples/AiDotNet/master/catalog/v1/index.json";
        internal const string EmbeddedIndexName = "AiDotNet.catalog.v1.index.json";
        internal static readonly TimeSpan RequestTimeout = TimeSpan.FromSeconds(10);
        internal static readonly TimeSpan PublishedLifetime = TimeSpan.FromMinutes(5);

        // After a failed download the shipped index serves searches, and the published one is tried again this soon.
        internal static readonly TimeSpan FallbackLifetime = TimeSpan.FromMinutes(1);

        private readonly HttpClient _client;
        private readonly Func<DateTimeOffset> _utcNow;
        private readonly Func<string> _embeddedIndex;
        private readonly SemaphoreSlim _refresh = new(1, 1);
        private ModelInfo[]? _models;
        private ModelInfo[]? _embedded;
        private DateTimeOffset _expiresAt;

        internal Catalog(HttpClient client, Func<DateTimeOffset> utcNow, Func<string> embeddedIndex)
        {
            _client = client;
            _utcNow = utcNow;
            _embeddedIndex = embeddedIndex;
        }

        internal async Task<IReadOnlyList<ModelInfo>> SearchAsync(string query, CancellationToken cancellationToken)
        {
            if (query is null) throw new ArgumentNullException(nameof(query));
            cancellationToken.ThrowIfCancellationRequested();

            ModelInfo[] models;
            await _refresh.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                if (_models is null || _utcNow() >= _expiresAt)
                {
                    try
                    {
                        _models = Parse(await DownloadAsync(cancellationToken).ConfigureAwait(false));
                        _expiresAt = _utcNow() + PublishedLifetime;
                    }
                    catch (Exception ex) when (!cancellationToken.IsCancellationRequested
                        && ex is HttpRequestException or TaskCanceledException or JsonException)
                    {
                        // Unreachable, timed out or malformed: search the shipped index, keep any previous good copy,
                        // and try the published index again shortly.
                        System.Diagnostics.Trace.TraceWarning(
                            $"AiDotNet model catalog: the published index could not be used ({ex.GetType().Name}: {ex.Message}); "
                            + "searching the index shipped with this library.");
                        _models ??= _embedded ??= Parse(_embeddedIndex());
                        _expiresAt = _utcNow() + FallbackLifetime;
                    }
                }
                models = _models;
            }
            finally
            {
                _refresh.Release();
            }

            return models.Where(model => model.ModelId.IndexOf(query, StringComparison.OrdinalIgnoreCase) >= 0
                || model.Description.IndexOf(query, StringComparison.OrdinalIgnoreCase) >= 0).ToArray();
        }

        private async Task<string> DownloadAsync(CancellationToken cancellationToken)
        {
            using var response = await _client.GetAsync(IndexUrl, cancellationToken).ConfigureAwait(false);
            response.EnsureSuccessStatusCode();
            return await response.Content.ReadAsStringAsync().ConfigureAwait(false);
        }

        internal static ModelInfo[] Parse(string json)
        {
            var entries = JsonConvert.DeserializeObject<ModelInfo[]>(json);
            if (entries is null || entries.Any(entry => entry is null))
                throw new JsonSerializationException("The model catalog must contain an array of model entries.");
            return entries;
        }

        internal static string LoadEmbeddedIndex()
        {
            using var stream = typeof(ModelHub).Assembly.GetManifestResourceStream(EmbeddedIndexName)
                ?? throw new InvalidOperationException($"The shipped model catalog resource '{EmbeddedIndexName}' is missing.");
            using var reader = new StreamReader(stream);
            return reader.ReadToEnd();
        }
    }
}

/// <summary>A pretrained checkpoint published in the AiDotNet catalog.</summary>
public sealed class ModelInfo
{
    [JsonConstructor]
    internal ModelInfo(string modelId, string description, string revision)
    {
        if (string.IsNullOrWhiteSpace(modelId) || string.IsNullOrWhiteSpace(description))
            throw new JsonSerializationException("A model catalog entry requires a model ID and description.");
        if (revision is null || revision.Length != 40 || !revision.All(Uri.IsHexDigit))
            throw new JsonSerializationException("A model catalog entry requires a full Hugging Face commit SHA.");
        ModelId = modelId;
        Description = description;
        Revision = revision;
    }

    /// <summary>The Hugging Face repository ID accepted by <see cref="Pretrained.PretrainedSource.HuggingFace"/>.</summary>
    public string ModelId { get; }

    /// <summary>A short description of the checkpoint and its intended use.</summary>
    public string Description { get; }

    /// <summary>The exact repository commit to pass to <see cref="Pretrained.PretrainedSource.WithRevision"/>.</summary>
    public string Revision { get; }
}
