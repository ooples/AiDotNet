using AiDotNet.Data.Loaders;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Data.Text.Benchmarks;

/// <summary>
/// Loads the WikiText-2 language modeling dataset (≈ 2M tokens train, ≈ 245k val, ≈ 281k test
/// from Wikipedia articles).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// WikiText-2 expects:
/// <code>
/// {DataPath}/wikitext-2-raw/
///   wiki.train.raw
///   wiki.valid.raw
///   wiki.test.raw
/// </code>
/// Features are input token sequences Tensor[N, SequenceLength].
/// Labels are next-token target sequences Tensor[N, SequenceLength] (shifted by 1).
/// </para>
/// <para>
/// Uses the <c>wikitext-2-raw-v1</c> archive flavor (preserves original casing
/// and punctuation), which is the modern standard for subword-tokenizer
/// pipelines. The companion <see cref="WikiText103DataLoader{T}"/> uses the
/// older tokenized flavor for backward compatibility — pick whichever matches
/// your tokenizer.
/// </para>
/// </remarks>
public class WikiText2DataLoader<T> : InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>>
{
    private readonly WikiText2DataLoaderOptions _options;
    private readonly string _dataPath;
    private int _sampleCount;

    /// <inheritdoc/>
    public override string Name => "WikiText-2";
    /// <inheritdoc/>
    public override string Description => "WikiText-2 language modeling dataset";
    /// <inheritdoc/>
    public override int TotalCount => _sampleCount;
    /// <inheritdoc/>
    public override int FeatureCount => _options.SequenceLength;
    /// <inheritdoc/>
    public override int OutputDimension => _options.SequenceLength;

    /// <summary>Creates a new WikiText-2 data loader.</summary>
    public WikiText2DataLoader(WikiText2DataLoaderOptions? options = null)
    {
        _options = options ?? new WikiText2DataLoaderOptions();
        _dataPath = _options.DataPath ?? DatasetDownloader.GetDefaultDataPath("wikitext-2");
    }

    // Original Salesforce/MetaMind S3 mirror was decommissioned (returns HTTP 403
    // as of 2026-05; see #1284). Switched to the canonical Smerity mirror — same
    // archive, hosted by the original WikiText paper author.
    private static readonly string DownloadUrl =
        "https://wikitext.smerity.com/wikitext-2-raw-v1.zip";

    private static string SplitFileName(Geometry.DatasetSplit split) => split switch
    {
        Geometry.DatasetSplit.Train => "wiki.train.raw",
        Geometry.DatasetSplit.Test => "wiki.test.raw",
        Geometry.DatasetSplit.Validation => "wiki.valid.raw",
        // Reject unknown enum values rather than silently coercing to the
        // train split — a typo'd cast or a future DatasetSplit member added
        // upstream would otherwise return wrong data with no diagnostic.
        _ => throw new ArgumentOutOfRangeException(
            nameof(split),
            split,
            $"Unsupported {nameof(Geometry.DatasetSplit)} for WikiText-2 (only Train / Validation / Test).")
    };

    /// <summary>
    /// Loads the raw, unprocessed text content for the requested split,
    /// auto-downloading via <see cref="WikiText2DataLoaderOptions.AutoDownload"/>
    /// if the file is not already cached. Lets consumers run their own
    /// tokenizer (BPE, SentencePiece, etc.) instead of the built-in
    /// whitespace tokenization that <see cref="LoadAsync(CancellationToken)"/>
    /// applies internally.
    /// </summary>
    /// <param name="split">Which WikiText-2 split to read.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>The raw text contents of the requested split file.</returns>
    /// <remarks>
    /// Honors the same <see cref="WikiText2DataLoaderOptions.DataPath"/> and
    /// <see cref="WikiText2DataLoaderOptions.AutoDownload"/> options as
    /// <see cref="LoadAsync(CancellationToken)"/>. Independent of the loader's
    /// load-state, so it is safe to call without first calling LoadAsync.
    /// </remarks>
    public async Task<string> LoadRawTextAsync(
        Geometry.DatasetSplit split,
        CancellationToken cancellationToken = default)
    {
        string filePath = await EnsureSplitFileAsync(SplitFileName(split), cancellationToken).ConfigureAwait(false);
        return await FilePolyfill.ReadAllTextAsync(filePath, cancellationToken).ConfigureAwait(false);
    }

    private async Task<string> EnsureSplitFileAsync(string splitFile, CancellationToken cancellationToken)
    {
        string filePath = Path.Combine(ResolveDataDir(), splitFile);

        if (!File.Exists(filePath) && _options.AutoDownload)
        {
            try
            {
                await DatasetDownloader.DownloadAndExtractZipAsync(
                    DownloadUrl, _dataPath, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                throw new InvalidOperationException(
                    $"Failed to download WikiText-2 from {DownloadUrl}. " +
                    $"Check your network connection or download manually to {_dataPath}.",
                    ex);
            }

            filePath = Path.Combine(ResolveDataDir(), splitFile);
        }

        if (!File.Exists(filePath))
        {
            string hint = _options.AutoDownload
                ? "Auto-download completed but the expected file was not found. " +
                  $"The archive may have a different internal layout. " +
                  $"Check {_dataPath} for extracted contents."
                : $"Enable AutoDownload or download and extract {DownloadUrl} to {_dataPath}.";
            throw new FileNotFoundException(
                $"WikiText-2 data not found at {filePath}. {hint}");
        }

        return filePath;
    }

    /// <inheritdoc/>
    protected override async Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        string filePath = await EnsureSplitFileAsync(SplitFileName(_options.Split), cancellationToken).ConfigureAwait(false);
        string text = await FilePolyfill.ReadAllTextAsync(filePath, cancellationToken).ConfigureAwait(false);

        // Tokenize entire text
        var tokens = TextLoaderHelper.Tokenize(text);
        if (tokens.Count < 2)
            throw new InvalidDataException(
                $"WikiText-2 split file at {filePath} is empty or truncated " +
                $"(got {tokens.Count} tokens, need ≥ 2 for next-token prediction).");

        // Build vocabulary
        var vocabulary = TextLoaderHelper.BuildVocabulary(tokens, tokens.Count, _options.VocabularySize);

        // Encode all tokens
        int seqLen = _options.SequenceLength;
        int numSequences = (tokens.Count - 1) / seqLen; // -1 for the target offset

        if (_options.MaxSamples.HasValue && _options.MaxSamples.Value < numSequences)
            numSequences = _options.MaxSamples.Value;

        _sampleCount = numSequences;
        var featuresData = new int[numSequences * seqLen];
        var labelsData = new int[numSequences * seqLen];

        for (int i = 0; i < numSequences; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int startIdx = i * seqLen;
            int featureOffset = i * seqLen;

            for (int j = 0; j < seqLen; j++)
            {
                int tokenIdx = startIdx + j;
                string inputToken = tokenIdx < tokens.Count ? tokens[tokenIdx] : string.Empty;
                string targetToken = (tokenIdx + 1) < tokens.Count ? tokens[tokenIdx + 1] : string.Empty;

                int inputId = vocabulary.TryGetValue(inputToken, out int iid) ? iid : 1;
                int targetId = vocabulary.TryGetValue(targetToken, out int tid) ? tid : 1;

                featuresData[featureOffset + j] = inputId;
                labelsData[featureOffset + j] = targetId;
            }
        }

        LoadedFeatures = new Tensor<int>(featuresData, new[] { numSequences, seqLen }).Cast<T>();
        LoadedLabels = new Tensor<int>(labelsData, new[] { numSequences, seqLen }).Cast<T>();
        InitializeIndices(numSequences);
    }

    /// <inheritdoc/>
    protected override void UnloadDataCore()
    {
        LoadedFeatures = default; LoadedLabels = default; Indices = null; _sampleCount = 0;
    }

    /// <inheritdoc/>
    protected override (Tensor<T> Features, Tensor<T> Labels) ExtractBatch(int[] indices)
    {
        var features = LoadedFeatures ?? throw new InvalidOperationException("Features not loaded.");
        var labels = LoadedLabels ?? throw new InvalidOperationException("Labels not loaded.");
        return (TextLoaderHelper.ExtractTensorBatch(features, indices), TextLoaderHelper.ExtractTensorBatch(labels, indices));
    }

    /// <inheritdoc/>
    public override (IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Train,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Validation,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Test) Split(
        double trainRatio = 0.7, double validationRatio = 0.15, int? seed = null)
    {
        EnsureLoaded();
        ValidateSplitRatios(trainRatio, validationRatio);
        var (trainSize, valSize, _) = ComputeSplitSizes(_sampleCount, trainRatio, validationRatio);
        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        var shuffled = Enumerable.Range(0, _sampleCount).OrderBy(_ => random.Next()).ToArray();
        var features = LoadedFeatures ?? throw new InvalidOperationException("Not loaded.");
        var labels = LoadedLabels ?? throw new InvalidOperationException("Not loaded.");
        var trainIndices = shuffled.Take(trainSize).ToArray();
        var valIndices = shuffled.Skip(trainSize).Take(valSize).ToArray();
        var testIndices = shuffled.Skip(trainSize + valSize).ToArray();
        return (
            new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(TextLoaderHelper.ExtractTensorBatch(features, trainIndices), TextLoaderHelper.ExtractTensorBatch(labels, trainIndices)),
            new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(TextLoaderHelper.ExtractTensorBatch(features, valIndices), TextLoaderHelper.ExtractTensorBatch(labels, valIndices)),
            new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(TextLoaderHelper.ExtractTensorBatch(features, testIndices), TextLoaderHelper.ExtractTensorBatch(labels, testIndices))
        );
    }

    private string ResolveDataDir()
    {
        // The wikitext-2-raw-v1 archive extracts to a `wikitext-2-raw/` subdir.
        string subDir = Path.Combine(_dataPath, "wikitext-2-raw");
        if (Directory.Exists(subDir) &&
            Directory.EnumerateFiles(subDir, "wiki.*.raw").Any())
            return subDir;
        return _dataPath;
    }
}
