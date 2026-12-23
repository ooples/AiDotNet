using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;
using Newtonsoft.Json.Linq;

namespace AiDotNet.RetrievalAugmentedGeneration.QueryExpansion;

/// <summary>
/// Expands queries with the words a SPLADE model finds fitting (Formal et al. 2021).
/// </summary>
/// <remarks>
/// <para>
/// The model gives every vocabulary word a weight for the query. The strongest words that the query doesn't contain are added to
/// it, each repeated by its rounded weight. Words are pooled by their maximum over the query's tokens, as in the published SPLADE
/// checkpoints.
/// </para>
/// <para><b>For Beginners:</b> People and documents often use different words for one thing. This asks a trained model which other
/// words fit your question and adds them, so that a keyword search finds more.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // The folder holds a SPLADE checkpoint: config.json, the tokenizer and the safetensors weights.
/// var expander = new LearnedSparseEncoderExpansion("models/splade", maxExpansionTerms: 10, minTermWeight: 0.5);
/// List&lt;string&gt; queries = expander.ExpandQuery("climate change mitigation");
/// </code>
/// </example>
[ComponentType(ComponentType.QueryExpander)]
[PipelineStage(PipelineStage.QueryProcessing)]
public class LearnedSparseEncoderExpansion : QueryExpansionBase
{
    private readonly string _modelPath;
    private readonly int _maxExpansionTerms;
    private readonly double _minTermWeight;
    private readonly Lazy<(SPLADE<float> Model, ITokenizer Tokenizer)> _splade;

    /// <summary>
    /// Creates the expansion; the model is read at the first query.
    /// </summary>
    /// <param name="modelPath">The folder of a SPLADE checkpoint in Hugging Face format.</param>
    /// <param name="maxExpansionTerms">The most words to add.</param>
    /// <param name="minTermWeight">The least weight a word needs to be added.</param>
    public LearnedSparseEncoderExpansion(
        string modelPath,
        int maxExpansionTerms,
        double minTermWeight)
    {
        Guard.NotNull(modelPath);
        if (maxExpansionTerms <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxExpansionTerms), "Max expansion terms must be positive");
        if (double.IsNaN(minTermWeight))
            throw new ArgumentOutOfRangeException(nameof(minTermWeight), "The least weight must be a number.");

        _modelPath = modelPath;
        _maxExpansionTerms = maxExpansionTerms;
        _minTermWeight = minTermWeight;
        _splade = new Lazy<(SPLADE<float>, ITokenizer)>(Load);
    }

    /// <inheritdoc />
    public override List<string> ExpandQuery(string query)
    {
        if (string.IsNullOrWhiteSpace(query))
            throw new ArgumentException("Query cannot be null or whitespace", nameof(query));

        var terms = ExpansionTerms(query);
        var queries = new List<string> { query };
        if (terms.Count > 0)
            queries.Add(string.Join(" ", new[] { query }.Concat(terms.SelectMany(term =>
                Enumerable.Repeat(term.Word, Math.Max(1, (int)Math.Round(term.Weight, MidpointRounding.AwayFromZero)))))));
        return queries;
    }

    /// <summary>The strongest whole words the query doesn't contain.</summary>
    private List<(string Word, float Weight)> ExpansionTerms(string query)
    {
        var (model, tokenizer) = _splade.Value;
        float[] weights = model.Embed(query).AsSpan().ToArray();
        var own = new HashSet<string>(tokenizer.Tokenize(query), StringComparer.Ordinal);
        return Enumerable.Range(0, weights.Length)
            .Where(id => weights[id] > 0 && weights[id] >= _minTermWeight)
            .OrderByDescending(id => weights[id])
            .Select(id => (Word: tokenizer.Vocabulary.GetToken(id) ?? string.Empty, Weight: weights[id]))
            // "##..." continues a word, "[...]" is a special token, and punctuation searches for nothing.
            .Where(term => term.Word.Length > 0 && term.Word.All(char.IsLetterOrDigit) && !own.Contains(term.Word))
            .Take(_maxExpansionTerms)
            .ToList();
    }

    private (SPLADE<float>, ITokenizer) Load()
    {
        string folder = BertCheckpoint.Folder(_modelPath);
        string configPath = System.IO.Path.Combine(folder, "config.json");
        if (!System.IO.File.Exists(configPath))
            throw new System.IO.FileNotFoundException(
                $"No SPLADE checkpoint at \"{_modelPath}\": its config.json is missing.", configPath);
        var config = JObject.Parse(System.IO.File.ReadAllText(configPath));
        int Size(string name) => config[name]?.Value<int>()
            ?? throw new System.IO.InvalidDataException($"{configPath} has no \"{name}\"; a BERT configuration is needed.");

        int positions = Size("max_position_embeddings");
        var options = new SPLADEOptions
        {
            VocabSize = Size("vocab_size"),
            EmbeddingDimension = Size("hidden_size"),
            NumLayers = Size("num_hidden_layers"),
            NumHeads = Size("num_attention_heads"),
            FeedForwardDim = Size("intermediate_size"),
            MaxPositionEmbeddings = positions,
            MaxSequenceLength = Math.Min(positions, new SPLADEOptions().MaxSequenceLength),
            Pooling = SpladePooling.Max,
            PretrainedModelPath = folder,
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: options.EmbeddingDimension,
            outputSize: options.VocabSize);
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(folder);
        return (new SPLADE<float>(architecture, options, tokenizer), tokenizer);
    }
}
