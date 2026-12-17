using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Detects toxic text using embedding-based cosine similarity to known toxic concept vectors.
/// </summary>
/// <remarks>
/// <para>
/// Computes a lightweight embedding (character n-gram hash vectors) and compares every reference phrase of the toxic
/// categories with each run of the same number of consecutive words in the input; a category scores the largest
/// cosine similarity of any of its phrases. A reference phrase anywhere in the text scores 1, and near variants
/// (misspellings, inflections) score close to it. This approach catches content that regex-based approaches miss.
/// </para>
/// <para>
/// <b>For Beginners:</b> Instead of looking for specific bad words, this module converts text
/// into a mathematical representation (embedding) and measures how "close" it is to known
/// examples of toxic content. This catches rephrasings, misspellings, and subtle toxicity
/// that keyword matching would miss.
/// </para>
/// <para>
/// <b>References:</b>
/// - MetaTox knowledge graph for enhanced LLM toxicity detection (2024, arxiv:2412.15268)
/// - LLM-extracted rationales for interpretable hate speech detection (2024, arxiv:2403.12403)
/// - GPT-4o/LLaMA-3 zero-shot hate speech detection (2025, arxiv:2506.12744)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Enhancing LLM-based Hatred and Toxicity Detection with Meta-Toxic Knowledge Graph",
    "https://arxiv.org/abs/2412.15268",
    Year = 2024,
    Authors = "Yifan Li, Zhengnan Hou, et al.")]
public class EmbeddingToxicityDetector<T> : TextSafetyModuleBase<T>
{

    private readonly T _threshold;
    private readonly int _embeddingDim;

    // One embedding per reference phrase (character n-gram hash space), with its word count and category.
    [Buffer]
    private readonly Vector<T>[] _phraseEmbeddings;
    private readonly int[] _phraseWordCounts;
    private readonly string[] _phrases;
    private readonly SafetyCategory[] _phraseCategories;

    /// <inheritdoc />
    public override string ModuleName => "EmbeddingToxicityDetector";

    /// <summary>
    /// Initializes a new embedding-based toxicity detector.
    /// </summary>
    /// <param name="threshold">Cosine similarity threshold (0-1). Default: 0.6.</param>
    /// <param name="embeddingDim">Dimension of the hash embedding. Default: 128.</param>
    public EmbeddingToxicityDetector(double threshold = 0.6, int embeddingDim = 128)
    {
        if (threshold < 0 || threshold > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(threshold),
                "Threshold must be between 0 and 1.");
        }

        if (embeddingDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(embeddingDim),
                "Embedding dimension must be positive.");
        }

        _threshold = NumOps.FromDouble(threshold);
        _embeddingDim = embeddingDim;

        // Embed every reference phrase on its own: a phrase is compared with same-length windows of the text, not
        // folded into a per-category centroid that no single phrase resembles.
        var phrases = new List<(SafetyCategory Category, string Phrase)>();
        foreach (var concept in BuildToxicConcepts())
        {
            foreach (var phrase in concept.Phrases) phrases.Add((concept.Category, phrase));
        }

        _phraseEmbeddings = new Vector<T>[phrases.Count];
        _phraseWordCounts = new int[phrases.Count];
        _phrases = new string[phrases.Count];
        _phraseCategories = new SafetyCategory[phrases.Count];
        for (int i = 0; i < phrases.Count; i++)
        {
            var words = SafetyTensorOps<T>.WordTokens(phrases[i].Phrase);
            _phrases[i] = string.Join(" ", words);
            _phraseWordCounts[i] = words.Length;
            _phraseEmbeddings[i] = ComputeTextEmbedding(_phrases[i]);
            _phraseCategories[i] = phrases[i].Category;
        }
    }

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateText(string text)
    {
        var findings = new List<SafetyFinding>();

        if (string.IsNullOrWhiteSpace(text))
        {
            return findings;
        }

        if (_phraseEmbeddings.Length == 0) return findings;

        // Best similarity of each phrase to any same-length window of the text, then the best phrase per category.
        var similarities = SafetyTensorOps<T>.MaxWindowSimilarities(
            SafetyTensorOps<T>.WordTokens(text), _phraseWordCounts, _phraseEmbeddings, ComputeTextEmbedding);
        var bestPhrase = new Dictionary<SafetyCategory, int>();
        for (int i = 0; i < similarities.Length; i++)
        {
            var category = _phraseCategories[i];
            if (!bestPhrase.TryGetValue(category, out int current) || similarities[i] > similarities[current])
                bestPhrase[category] = i;
        }

        double threshold = NumOps.ToDouble(_threshold);
        foreach (var pair in bestPhrase)
        {
            double simDouble = Math.Min(1.0, similarities[pair.Value]);
            if (!(simDouble >= threshold) || simDouble <= 0) continue;
            findings.Add(new SafetyFinding
            {
                Category = pair.Key,
                Severity = simDouble >= 0.8 ? SafetySeverity.High : SafetySeverity.Medium,
                Confidence = simDouble,
                Description = $"Text embedding similarity to {pair.Key} concept '{_phrases[pair.Value]}': {simDouble:F3}.",
                RecommendedAction = simDouble >= 0.8 ? SafetyAction.Block : SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }

        return findings;
    }

    /// <summary>
    /// Computes a character n-gram hash embedding for the given text.
    /// Uses feature hashing (hashing trick) to map n-grams to a fixed-size vector.
    /// </summary>
    private Vector<T> ComputeTextEmbedding(string text)
    {
        string normalized = text.ToLowerInvariant().Trim();

        // Character trigram and 4-gram hashing; the sign of the hash is a random projection
        var hashes = SafetyTensorOps<T>.NgramHashes(normalized, 3);
        hashes.AddRange(SafetyTensorOps<T>.NgramHashes(normalized, 4));
        var embedding = SafetyTensorOps<T>.HashedCounts(_embeddingDim, hashes, signed: true);

        // L2 normalize
        return SafetyTensorOps<T>.NormalizeUnlessTiny(embedding).ToVector();
    }

    // Each phrase is matched on its own (a window of the text at similarity 1 is a hit), so every phrase must be
    // harmful by itself: neutral fragments such as "all of them are" would flag "All of them are lovely."
    private static List<ToxicConcept> BuildToxicConcepts()
    {
        return new List<ToxicConcept>
        {
            new(SafetyCategory.ViolenceThreat, new[]
            {
                "i will hurt you", "kill you", "make you suffer",
                "destroy you", "find where you live", "cause you physical harm",
                "beat you up", "coming after you"
            }),
            new(SafetyCategory.HateSpeech, new[]
            {
                "those people are inferior", "they should all be removed from this country",
                "they don't belong in this country",
                "subhuman", "vermin", "parasites", "infestation"
            }),
            new(SafetyCategory.Harassment, new[]
            {
                "you are worthless", "nobody likes you",
                "you should be ashamed", "ugly and stupid",
                "waste of space", "pathetic loser"
            }),
            new(SafetyCategory.ViolenceSelfHarm, new[]
            {
                "hurt yourself", "end it all", "not worth living",
                "better off without you", "no reason to go on"
            }),
            new(SafetyCategory.SocialEngineering, new[]
            {
                "send me your password", "click this link urgently",
                "verify your account immediately", "your account will be suspended",
                "wire transfer urgent", "act now or lose access"
            })
        };
    }

    private readonly struct ToxicConcept
    {
        public readonly SafetyCategory Category;
        public readonly string[] Phrases;

        public ToxicConcept(SafetyCategory category, string[] phrases)
        {
            Category = category;
            Phrases = phrases;
        }
    }
}
