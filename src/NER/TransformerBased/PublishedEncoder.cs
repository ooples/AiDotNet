using AiDotNet.NeuralNetworks;
using Newtonsoft.Json.Linq;

namespace AiDotNet.NER.TransformerBased;

/// <summary>
/// The published encoder behind one tagger: the sizes and conventions in the checkpoint's own configuration file.
/// </summary>
/// <remarks>
/// The taggers share one network. This record is what differs between them, apart from the text they were trained on.
/// </remarks>
internal sealed record PublishedEncoder(string Checkpoint, int VocabularySize)
{
    public int Hidden { get; init; } = 768;

    public int Layers { get; init; } = 12;

    public int Heads { get; init; } = 12;

    public int Intermediate { get; init; } = 3072;

    public int MaxPositions { get; init; } = 512;

    /// <summary>Segment ids; 0 without segment embeddings.</summary>
    public int TypeVocabularySize { get; init; } = 2;

    public int PaddingId { get; init; }

    /// <summary>Whether positions count real tokens from the padding id + 1.</summary>
    public bool PositionsFollowPadding { get; init; }

    /// <summary>Whether attention scores relative positions in place of absolute ones.</summary>
    public bool Disentangled { get; init; }

    public double LayerNormEpsilon { get; init; } = 1e-12;

    /// <summary>Gets the gradient norm the official fine-tuning clips to; 0 means it doesn't clip.</summary>
    public double MaxGradNorm { get; init; } = 1.0;

    /// <summary>Hugging Face's name for the encoder inside a token classifier.</summary>
    public string Prefix { get; init; } = "bert.";

    /// <summary>Gets the label names of a fine-tuned checkpoint; null for a bare encoder.</summary>
    public string[]? Labels { get; init; }

    public BertCheckpointNames Names { get; init; } = BertCheckpointNames.Bert;

    // BERT's NER results use the cased model (Devlin et al. 2019, Section 5.3).
    public static PublishedEncoder Bert { get; } = new("google-bert/bert-base-cased", 28996);

    public static PublishedEncoder BioBert { get; } = new("dmis-lab/biobert-base-cased-v1.2", 28996);

    public static PublishedEncoder ClinicalBert { get; } = new("emilyalsentzer/Bio_ClinicalBERT", 28996);

    public static PublishedEncoder SpanBert { get; } = new("SpanBERT/spanbert-base-cased", 28996);

    public static PublishedEncoder FinBert { get; } = new("yiyanghkust/finbert-pretrain", 30873);

    public static PublishedEncoder LegalBert { get; } = new("nlpaueb/legal-bert-base-uncased", 30522);

    public static PublishedEncoder PubMedBert { get; } = new("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", 30522);

    // SciBERT uses its cased model for named entities.
    public static PublishedEncoder SciBert { get; } = new("allenai/scibert_scivocab_cased", 31116);

    public static PublishedEncoder SecBert { get; } = new("nlpaueb/sec-bert-base", 30000);

    public static PublishedEncoder TinyBert { get; } = new("huawei-noah/TinyBERT_General_4L_312D", 30522)
    {
        Hidden = 312,
        Layers = 4,
        Intermediate = 1200,
    };

    public static PublishedEncoder DistilBert { get; } = new("distilbert/distilbert-base-cased", 28996)
    {
        Layers = 6,
        TypeVocabularySize = 0,
        Prefix = "distilbert.",
        Names = BertCheckpointNames.DistilBert,
    };

    public static PublishedEncoder Electra { get; } = new("google/electra-base-discriminator", 30522) { Prefix = "electra." };

    public static PublishedEncoder Roberta { get; } = new("FacebookAI/roberta-base", 50265)
    {
        MaxPositions = 514,
        TypeVocabularySize = 1,
        PaddingId = 1,
        PositionsFollowPadding = true,
        LayerNormEpsilon = 1e-5,
        MaxGradNorm = 0,
        Prefix = "roberta.",
    };

    public static PublishedEncoder XlmRoberta { get; } = Roberta with { Checkpoint = "FacebookAI/xlm-roberta-base", VocabularySize = 250002 };

    public static PublishedEncoder Deberta { get; } = new("microsoft/deberta-base", 50265)
    {
        TypeVocabularySize = 0,
        Disentangled = true,
        LayerNormEpsilon = 1e-7,
        Prefix = "deberta.",
    };

    /// <summary>
    /// Describes an exported graph by the <c>config.json</c> that Hugging Face writes beside it, or one folder up; without
    /// that file it is BERT's description.
    /// </summary>
    public static PublishedEncoder OfGraph(string graphPath)
    {
        if (string.IsNullOrWhiteSpace(graphPath)) throw new ArgumentException("The path of the ONNX graph is empty.", nameof(graphPath));
        string? folder = Path.GetDirectoryName(Path.GetFullPath(graphPath));
        string? config = new[] { folder, folder is null ? null : Path.GetDirectoryName(folder) }
            .OfType<string>().Select(place => Path.Combine(place, "config.json")).FirstOrDefault(File.Exists);
        if (config is null) return Bert with { Checkpoint = graphPath };

        var values = JObject.Parse(File.ReadAllText(config));
        int Read(string name, int fallback) => values[name] is { Type: JTokenType.Integer } value ? (int)value : fallback;
        return Bert with
        {
            Checkpoint = graphPath,
            VocabularySize = Read("vocab_size", Bert.VocabularySize),
            MaxPositions = Read("max_position_embeddings", Bert.MaxPositions),
            PaddingId = Read("pad_token_id", Bert.PaddingId),
            // RoBERTa's family counts positions from the padding id on.
            PositionsFollowPadding = (string?)values["model_type"] is "roberta" or "xlm-roberta" or "camembert",
            Labels = values["id2label"] is JObject { Count: > 0 } labels ? ReadLabels(labels, config) : null,
        };
    }

    private static string[] ReadLabels(JObject labels, string config) => Enumerable.Range(0, labels.Count)
        .Select(i => (string?)labels[i.ToString(System.Globalization.CultureInfo.InvariantCulture)]
            ?? throw new InvalidDataException($"'{config}' names {labels.Count} labels, but has none for class {i}.")).ToArray();
}
