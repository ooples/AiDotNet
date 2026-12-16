using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Agentic.Models.Local;

/// <summary>
/// Bridges a full repo <see cref="ITokenizer"/> to the engine's minimal <see cref="IGenerationTokenizer"/>
/// seam, so any AiDotNet tokenizer can drive <see cref="LocalEngineChatClient{T}"/>.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The library's tokenizers do a lot more than generation needs. This adapter
/// exposes just the three things the generation loop uses (encode, decode, end-of-sequence id), so you can
/// plug a real tokenizer into the local engine without it depending on the larger tokenizer surface.
/// </para>
/// </remarks>
public sealed class TokenizerGenerationAdapter : IGenerationTokenizer
{
    private readonly ITokenizer _tokenizer;

    /// <summary>
    /// Initializes a new adapter over the given tokenizer. The EOS id is resolved from the tokenizer's
    /// <see cref="AiDotNet.Tokenization.Models.SpecialTokens"/>.
    /// </summary>
    /// <param name="tokenizer">The tokenizer to wrap.</param>
    /// <param name="stopTokenIds">
    /// The token ids that end generation, for example every id in a Hugging Face config's <c>eos_token_id</c> list
    /// (<see cref="AiDotNet.ModelLoading.Pretrained.HuggingFaceConfig.EosTokenIds"/>). <c>null</c> uses the
    /// tokenizer's EOS id alone. A non-null list replaces that default, so pass the EOS id too if it should still
    /// stop generation; an empty list disables token-based stopping.
    /// </param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="tokenizer"/> is <c>null</c>.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="stopTokenIds"/> contains a negative id.</exception>
    public TokenizerGenerationAdapter(ITokenizer tokenizer, IReadOnlyList<int>? stopTokenIds = null)
    {
        Guard.NotNull(tokenizer);
        _tokenizer = tokenizer;
        EosTokenId = ResolveEosTokenId(tokenizer);

        if (stopTokenIds is null)
        {
            StopTokenIds = EosTokenId >= 0 ? new[] { EosTokenId } : Array.Empty<int>();
            return;
        }

        var stops = new List<int>(stopTokenIds.Count);
        foreach (var id in stopTokenIds)
        {
            if (id < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(stopTokenIds), id, "Stop token ids must be non-negative.");
            }

            if (!stops.Contains(id))
            {
                stops.Add(id);
            }
        }

        StopTokenIds = stops.AsReadOnly();
    }

    private static int ResolveEosTokenId(ITokenizer tokenizer)
    {
        var eosToken = tokenizer.SpecialTokens.EosToken;
        if (eosToken is null || eosToken.Trim().Length == 0)
        {
            return -1;
        }

        var ids = tokenizer.ConvertTokensToIds(new List<string> { eosToken });
        return ids.Count > 0 ? ids[0] : -1;
    }

    /// <inheritdoc/>
    public int EosTokenId { get; }

    /// <inheritdoc/>
    public IReadOnlyList<int> StopTokenIds { get; }

    /// <inheritdoc/>
    public IReadOnlyList<int> Encode(string text)
    {
        Guard.NotNull(text);
        return _tokenizer.Encode(text).TokenIds;
    }

    /// <inheritdoc/>
    public string Decode(IReadOnlyList<int> tokenIds)
    {
        Guard.NotNull(tokenIds);
        return _tokenizer.Decode(new List<int>(tokenIds), skipSpecialTokens: true);
    }
}
