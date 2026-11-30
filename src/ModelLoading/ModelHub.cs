using System.Net.Http;
using Newtonsoft.Json;

namespace AiDotNet.ModelLoading;

/// <summary>Discovers pretrained checkpoints in the versioned AiDotNet model catalog.</summary>
internal static class ModelHub
{
    private static readonly Catalog Shared = new(new HttpClient(), () => DateTimeOffset.UtcNow);

    /// <summary>Finds checkpoints whose model ID or description contains the query, ignoring case.</summary>
    /// <param name="query">Text to find. An empty string returns the entire catalog.</param>
    /// <returns>Matching checkpoints in catalog order, each with an immutable Hugging Face revision.</returns>
    /// <remarks>The downloaded index is shared across searches in this process for five minutes.</remarks>
    public static Task<IEnumerable<ModelInfo>> SearchAsync(string query) => Shared.SearchAsync(query);

    internal sealed class Catalog
    {
        private const string IndexUrl = "https://raw.githubusercontent.com/ooples/AiDotNet/master/catalog/v1/index.json";
        private readonly HttpClient _client;
        private readonly Func<DateTimeOffset> _utcNow;
        private readonly SemaphoreSlim _refresh = new(1, 1);
        private ModelInfo[]? _models;
        private DateTimeOffset _expiresAt;

        internal Catalog(HttpClient client, Func<DateTimeOffset> utcNow)
        {
            _client = client;
            _utcNow = utcNow;
        }

        internal async Task<IEnumerable<ModelInfo>> SearchAsync(string query)
        {
            if (query is null) throw new ArgumentNullException(nameof(query));

            ModelInfo[] models;
            await _refresh.WaitAsync().ConfigureAwait(false);
            try
            {
                if (_models is null || _utcNow() >= _expiresAt)
                {
                    string json = await _client.GetStringAsync(IndexUrl).ConfigureAwait(false);
                    var entries = JsonConvert.DeserializeObject<ModelInfo[]>(json);
                    if (entries is null || entries.Any(entry => entry is null))
                        throw new JsonSerializationException("The model catalog must contain an array of model entries.");
                    _models = entries;
                    _expiresAt = _utcNow().AddMinutes(5);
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
