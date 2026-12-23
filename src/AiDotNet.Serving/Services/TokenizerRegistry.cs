using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Associates a tokenizer with a served model by name. The generation engine is token-ID native;
/// the OpenAI-compatible API is text in/out, so it needs a tokenizer per model to bridge the two.
/// </summary>
public interface ITokenizerRegistry
{
    /// <summary>Tries to resolve the tokenizer registered for <paramref name="modelName"/>.</summary>
    bool TryGet(string modelName, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out ITokenizer? tokenizer);

    /// <summary>Loads a tokenizer from a local directory/file or a HuggingFace id and registers it.</summary>
    ITokenizer LoadAndRegister(string modelName, string pathOrName);

    /// <summary>Registers an already-constructed tokenizer for a model.</summary>
    /// <param name="modelName">The served model's name.</param>
    /// <param name="tokenizer">The model's tokenizer.</param>
    /// <param name="stopTokenIds">Token ids that end generation for this model besides the tokenizer's EOS token,
    /// such as every <c>eos_token_id</c> its Hugging Face config lists. <c>null</c> registers none.</param>
    void Register(string modelName, ITokenizer tokenizer, IReadOnlyList<int>? stopTokenIds = null);

    /// <summary>
    /// Gets the token ids that end generation for <paramref name="modelName"/> besides the tokenizer's EOS token:
    /// those given to <see cref="Register"/>, or the <c>eos_token_id</c> list of the <c>config.json</c> found beside
    /// the tokenizer by <see cref="LoadAndRegister"/>. Empty when none are known.
    /// </summary>
    IReadOnlyList<int> GetStopTokenIds(string modelName);

    /// <summary>Removes a model's tokenizer (e.g. on unload).</summary>
    bool Remove(string modelName);
}

/// <summary>Thread-safe in-memory <see cref="ITokenizerRegistry"/>.</summary>
public sealed class TokenizerRegistry : ITokenizerRegistry
{
    private readonly ConcurrentDictionary<string, ITokenizer> _map = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, IReadOnlyList<int>> _stopTokenIds = new(StringComparer.OrdinalIgnoreCase);
    private readonly IChatTemplateRegistry? _chatTemplates;

    public TokenizerRegistry(IChatTemplateRegistry? chatTemplates = null)
    {
        _chatTemplates = chatTemplates;
    }

    /// <inheritdoc/>
    public bool TryGet(string modelName, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out ITokenizer? tokenizer)
        => _map.TryGetValue(modelName, out tokenizer);

    /// <inheritdoc/>
    public void Register(string modelName, ITokenizer tokenizer, IReadOnlyList<int>? stopTokenIds = null)
    {
        Guard.NotNullOrEmpty(modelName);
        Guard.NotNull(tokenizer);
        _map[modelName] = tokenizer;
        _stopTokenIds[modelName] = stopTokenIds is null ? Array.Empty<int>() : new List<int>(stopTokenIds).AsReadOnly();
    }

    /// <inheritdoc/>
    public IReadOnlyList<int> GetStopTokenIds(string modelName)
        => _stopTokenIds.TryGetValue(modelName, out var ids) ? ids : Array.Empty<int>();

    /// <inheritdoc/>
    public bool Remove(string modelName)
    {
        _stopTokenIds.TryRemove(modelName, out _);
        _chatTemplates?.Remove(modelName);
        return _map.TryRemove(modelName, out _);
    }

    /// <inheritdoc/>
    public ITokenizer LoadAndRegister(string modelName, string pathOrName)
    {
        Guard.NotNullOrEmpty(modelName);
        if (string.IsNullOrWhiteSpace(pathOrName))
            throw new ArgumentException("Tokenizer path or name is required.", nameof(pathOrName));

        // A file (e.g. tokenizer.json) resolves to its containing directory; a directory or a
        // HuggingFace id is passed through to AutoTokenizer as-is.
        string target = File.Exists(pathOrName)
            ? Path.GetDirectoryName(Path.GetFullPath(pathOrName)) ?? pathOrName
            : pathOrName;

        var tokenizer = AutoTokenizer.FromPretrained(target);
        Register(modelName, tokenizer, ReadConfigEosTokenIds(target));

        if (_chatTemplates is not null && _chatTemplates.DetectFromTokenizerDirectory(target) is { } detectedTemplate)
        {
            _chatTemplates.Register(modelName, detectedTemplate);
        }

        return tokenizer;
    }

    // A Hugging Face checkpoint directory keeps config.json beside the tokenizer; its eos_token_id may list several
    // ids (Llama 3: <|end_of_text|> and <|eot_id|>), and generation must stop on every one of them.
    private static IReadOnlyList<int>? ReadConfigEosTokenIds(string directory)
    {
        string configPath = Path.Combine(directory, "config.json");
        if (!Directory.Exists(directory) || !File.Exists(configPath))
        {
            return null;
        }

        try
        {
            return HuggingFaceConfig.FromFile(configPath).EosTokenIds;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
            or InvalidDataException or ArgumentException or FormatException or InvalidCastException or OverflowException)
        {
            System.Diagnostics.Trace.TraceWarning($"[TokenizerRegistry] Could not read eos_token_id from '{configPath}': {ex.Message}");
            return null;
        }
    }
}
