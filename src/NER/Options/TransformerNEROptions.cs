using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NER.TransformerBased;
using AiDotNet.Onnx;

namespace AiDotNet.NER.Options;

/// <summary>
/// Base configuration options shared by all transformer-based NER models (BERT-NER, RoBERTa-NER,
/// DeBERTa-NER, ELECTRA-NER, etc.).
/// </summary>
/// <remarks>
/// <para>
/// Transformer-based NER models share a common architecture: a pre-trained transformer encoder
/// produces contextualized token representations, followed by a token classification head that
/// predicts BIO labels for each token. The key differences between variants are in the
/// pre-training strategy and attention mechanism, not the NER fine-tuning architecture.
///
/// The standard transformer NER architecture consists of:
/// 1. <b>Transformer encoder:</b> Multi-layer self-attention with feed-forward networks.
///    Each layer has multi-head attention (captures token-to-token relationships) and a
///    feed-forward network (transforms each token's representation independently).
/// 2. <b>Classification head:</b> A linear projection from hidden_size to num_labels,
///    optionally with a CRF layer for structured prediction.
/// 3. <b>Optional CRF:</b> Can be added on top of the transformer for structured decoding.
///
/// This base options class provides the shared parameters. Variant-specific options classes
/// (BERTNEROptions, RoBERTaNEROptions, etc.) can extend this with model-specific settings.
/// </para>
/// <para>
/// <b>For Beginners:</b> Transformer models are the most powerful NER architectures available.
/// They read text using "self-attention" - each word looks at every other word in the sentence
/// to understand context. This is more powerful than BiLSTM-CRF because transformers can
/// capture long-range dependencies (e.g., a pronoun referring to an entity mentioned 50 words ago).
///
/// The tradeoff is that transformer models are much larger (110M+ parameters for BERT-base vs
/// ~1M for BiLSTM-CRF) and slower to train. However, they achieve state-of-the-art accuracy
/// on all NER benchmarks.
/// </para>
/// </remarks>
public class TransformerNEROptions : NeuralNetworkOptions
{
    /// <summary>
    /// Initializes a new instance with BERT-base defaults.
    /// </summary>
    public TransformerNEROptions()
    {
    }

    /// <summary>
    /// Initializes a new instance by deep-copying all settings from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public TransformerNEROptions(TransformerNEROptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Variant = other.Variant;
        // Unset sizes stay unset, so a copy used for another published encoder takes that one's.
        _published = other._published;
        _hiddenDimension = other._hiddenDimension;
        _numAttentionHeads = other._numAttentionHeads;
        _numTransformerLayers = other._numTransformerLayers;
        _intermediateDimension = other._intermediateDimension;
        _vocabularySize = other._vocabularySize;
        _maxPositionEmbeddings = other._maxPositionEmbeddings;
        _embeddingDimension = other._embeddingDimension;
        _paddingTokenId = other._paddingTokenId;
        _attentionDropoutRate = other._attentionDropoutRate;
        PretrainedModelPath = other.PretrainedModelPath;
        _maxGradNorm = other._maxGradNorm;
        _numLabels = other._numLabels;
        MaxSequenceLength = other.MaxSequenceLength;
        UseCRF = other.UseCRF;
        ModelPath = other.ModelPath;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
        LearningRate = other.LearningRate;
        WarmupSteps = other.WarmupSteps;
        WarmupInitialLearningRate = other.WarmupInitialLearningRate;
        TotalTrainingSteps = other.TotalTrainingSteps;
        EndLearningRate = other.EndLearningRate;
        DropoutRate = other.DropoutRate;
        _labelNames = other._labelNames is null ? null : [.. other._labelNames];
        _standardLabels = [.. other._standardLabels];
    }

    #region Architecture

    // The published encoder of the model these options belong to; it answers for every size that was not set.
    private PublishedEncoder? _published;

    private PublishedEncoder Published => _published ?? PublishedEncoder.Bert;

    // The published sizes, or a standard BERT size (Turc et al. 2019 for the small ones) for any other variant.
    private (int Layers, int Hidden, int Heads, int Intermediate) Sizes => Variant switch
    {
        NERModelVariant.Tiny => (2, 128, 2, 512),
        NERModelVariant.Small => (4, 256, 4, 1024),
        NERModelVariant.Large => (24, 1024, 16, 4096),
        NERModelVariant.XLarge => (36, 1280, 20, 5120),
        _ => (Published.Layers, Published.Hidden, Published.Heads, Published.Intermediate),
    };

    internal void UsePublished(PublishedEncoder published) => _published = published;

    /// <summary>
    /// Gets or sets the number of token ids the encoder knows. Unset, it is the published model's
    /// (28,996 for BERT-base-cased, 50,265 for RoBERTa, 250,002 for XLM-R).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A tokenizer splits text into word pieces and gives each a number. This is how many
    /// numbers there are, so it must match the tokenizer.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int VocabularySize
    {
        get => _vocabularySize ?? Published.VocabularySize;
        set => _vocabularySize = Positive(value, nameof(VocabularySize));
    }
    private int? _vocabularySize;

    /// <summary>
    /// Gets or sets the rows of the position table, as the checkpoint counts them: 512, or 514 for RoBERTa and XLM-R,
    /// whose first two rows hold no position. For DeBERTa it is the largest relative distance.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int MaxPositionEmbeddings
    {
        get => _maxPositionEmbeddings ?? Published.MaxPositions;
        set => _maxPositionEmbeddings = Positive(value, nameof(MaxPositionEmbeddings));
    }
    private int? _maxPositionEmbeddings;

    /// <summary>
    /// Gets or sets the width of the token embeddings. Unset, it is <see cref="HiddenDimension"/>; any other width is
    /// projected to it, as ELECTRA-small does with 128.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int EmbeddingDimension
    {
        get => _embeddingDimension ?? HiddenDimension;
        set => _embeddingDimension = Positive(value, nameof(EmbeddingDimension));
    }
    private int? _embeddingDimension;

    /// <summary>
    /// Gets or sets the id that fills a batch's shorter sentences. The encoder never attends to it, and it gets no
    /// label. Unset, it is the published model's (0, or 1 for RoBERTa and XLM-R).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is negative.</exception>
    public int PaddingTokenId
    {
        get => _paddingTokenId ?? Published.PaddingId;
        set => _paddingTokenId = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(PaddingTokenId),
            $"The padding id cannot be negative. Got: {value}");
    }
    private int? _paddingTokenId;

    /// <summary>
    /// Gets or sets the dropout on the attention probabilities. Unset, it is <see cref="DropoutRate"/>, which the
    /// published models use for both.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is outside [0, 1).</exception>
    public double AttentionDropoutRate
    {
        get => _attentionDropoutRate ?? DropoutRate;
        set => _attentionDropoutRate = value >= 0 && value < 1 ? value : throw new ArgumentOutOfRangeException(
            nameof(AttentionDropoutRate), $"Attention dropout must be in [0, 1). Got: {value}");
    }
    private double? _attentionDropoutRate;

    private static int Positive(int value, string name) => value > 0
        ? value
        : throw new ArgumentOutOfRangeException(name, $"{name} must be positive. Got: {value}");

    /// <summary>
    /// Gets or sets the model size variant.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The variant fills in every size that is not set on its own:
    /// - <b>Tiny:</b> 2 layers, 128 hidden, 2 heads (~4M params)
    /// - <b>Small:</b> 4 layers, 256 hidden, 4 heads (~14M params)
    /// - <b>Base:</b> the published model's own sizes (12 layers, 768 hidden, 12 heads for most)
    /// - <b>Large:</b> 24 layers, 1024 hidden, 16 heads (~340M params, BERT-large)
    /// - <b>XLarge:</b> 36 layers, 1280 hidden, 20 heads (~680M params)
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> "Base" is the standard size that works well. "Large" gives better
    /// accuracy but needs more memory and compute.
    /// </para>
    /// </remarks>
    public NERModelVariant Variant { get; set; } = NERModelVariant.Base;

    /// <summary>
    /// Gets or sets the hidden dimension of the transformer encoder.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the width of the hidden states throughout the transformer. Unset, it is the published
    /// model's, and so are the head, layer and feed-forward sizes.
    ///
    /// Standard values:
    /// - <b>768:</b> BERT-base, RoBERTa-base, DeBERTa-base, ELECTRA-base, DistilBERT
    /// - <b>1024:</b> BERT-large, RoBERTa-large, DeBERTa-large
    /// - <b>312:</b> TinyBERT (4 layers)
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is the size of the internal representations. Larger values
    /// capture more information but require more memory. 768 is the standard for base models.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Sizes.Hidden;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(HiddenDimension),
                    $"Hidden dimension must be positive. Got: {value}");
            _hiddenDimension = value;
        }
    }
    private int? _hiddenDimension;

    /// <summary>
    /// Gets or sets the number of self-attention heads in each transformer layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Multi-head attention allows the model to attend to different types of relationships
    /// simultaneously. Each head has dimension = HiddenDimension / NumAttentionHeads.
    ///
    /// Standard values:
    /// - <b>12:</b> BERT-base (768/12 = 64 per head)
    /// - <b>16:</b> BERT-large (1024/16 = 64 per head)
    ///
    /// HiddenDimension must be divisible by NumAttentionHeads.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each attention head looks at the text from a different perspective.
    /// One head might focus on syntactic relationships (subject-verb), another on semantic
    /// relationships (synonyms), etc. More heads means more perspectives.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int NumAttentionHeads
    {
        get => _numAttentionHeads ?? Sizes.Heads;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(NumAttentionHeads),
                    $"Number of attention heads must be positive. Got: {value}");
            _numAttentionHeads = value;
        }
    }
    private int? _numAttentionHeads;

    /// <summary>
    /// Gets or sets the number of transformer encoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// More layers capture more complex patterns at the cost of compute:
    /// - <b>6:</b> DistilBERT (distilled from 12 layers)
    /// - <b>12:</b> BERT-base (standard)
    /// - <b>24:</b> BERT-large
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each layer processes the text through attention and feed-forward
    /// networks. Lower layers capture basic features, higher layers capture complex patterns.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int NumTransformerLayers
    {
        get => _numTransformerLayers ?? Sizes.Layers;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(NumTransformerLayers),
                    $"Number of transformer layers must be positive. Got: {value}");
            _numTransformerLayers = value;
        }
    }
    private int? _numTransformerLayers;

    /// <summary>
    /// Gets or sets the intermediate (feed-forward) dimension in each transformer layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The feed-forward network in each transformer layer expands the representation to this
    /// dimension, applies a non-linearity (GELU), then projects back to HiddenDimension.
    /// Typically 4x the hidden dimension.
    ///
    /// - <b>3072:</b> BERT-base (768 * 4)
    /// - <b>4096:</b> BERT-large (1024 * 4)
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This controls the size of an internal expansion layer. The
    /// transformer briefly expands each token's representation to capture more complex
    /// patterns, then compresses it back down. Default of 3072 follows BERT-base.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int IntermediateDimension
    {
        get => _intermediateDimension ?? Sizes.Intermediate;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(IntermediateDimension),
                    $"Intermediate dimension must be positive. Got: {value}");
            _intermediateDimension = value;
        }
    }
    private int? _intermediateDimension;

    /// <summary>
    /// Gets or sets the number of entity label classes in the BIO tagging scheme.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int NumLabels
    {
        get => _numLabels ?? Published.Labels?.Length ?? 9;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(NumLabels),
                    $"Number of labels must be positive. Got: {value}");
            _numLabels = value;
        }
    }
    private int? _numLabels;

    /// <summary>
    /// Gets or sets the maximum input sequence length in tokens.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Transformer models have a fixed maximum sequence length due to positional embeddings.
    /// Standard values:
    /// - <b>128:</b> Short texts, fast inference
    /// - <b>256:</b> Default for most NER tasks
    /// - <b>512:</b> BERT/RoBERTa maximum, for long documents
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Maximum number of tokens the model can process at once.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public int MaxSequenceLength
    {
        get => _maxSequenceLength;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(MaxSequenceLength),
                    $"Maximum sequence length must be positive. Got: {value}");
            _maxSequenceLength = value;
        }
    }
    private int _maxSequenceLength = 256;

    /// <summary>
    /// Gets or sets whether to use CRF decoding on top of the transformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Adding CRF on top of a transformer provides a modest improvement (0.3-0.5% F1) for
    /// NER by enforcing valid BIO transitions. However, the improvement is smaller than for
    /// BiLSTM-CRF because transformers already capture sequence-level patterns through
    /// self-attention. Default is false for pure transformer inference.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> CRF is less important for transformer models than for LSTM models.
    /// Set to true if you want maximum accuracy at the cost of slightly slower inference.
    /// </para>
    /// </remarks>
    public bool UseCRF { get; set; } = false;

    /// <summary>
    /// Gets or sets the BIO label names.
    /// </summary>
    /// <exception cref="ArgumentException">Thrown when value is null or empty.</exception>
    public string[] LabelNames
    {
        get => _labelNames ?? Published.Labels ?? _standardLabels;
        set
        {
            if (value is null || value.Length == 0)
                throw new ArgumentException("Label names array cannot be null or empty.", nameof(LabelNames));
            _labelNames = value;
        }
    }
    private string[]? _labelNames;

    private readonly string[] _standardLabels =
    [
        "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"
    ];

    #endregion

    #region Model Loading

    /// <summary>
    /// Gets or sets the path of an exported ONNX graph. When set, the model runs this graph, for prediction only, whichever
    /// constructor is used; null builds a new network that can be trained.
    /// </summary>
    public string? ModelPath { get; set; }

    /// <summary>
    /// Gets or sets a folder with a published checkpoint in Hugging Face's layout (<c>config.json</c> and
    /// <c>model.safetensors</c> or <c>pytorch_model.bin</c>). A native model starts from it instead of fresh weights:
    /// always the encoder, and the label head when the checkpoint has one of this model's size.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> These models only reach their published accuracy when they start from weights that
    /// were trained on a large amount of text. Download such a model and give its folder here.</para>
    /// </remarks>
    public string? PretrainedModelPath { get; set; }

    private double? _maxGradNorm;

    /// <summary>
    /// Gets or sets the norm that gradients are clipped to in training; 0 switches clipping off. Unset, it is the published
    /// model's: 1 as in BERT's, ELECTRA's and DeBERTa's official code, off for RoBERTa and XLM-R, whose official fine-tuning
    /// doesn't clip. An optimizer you pass in also applies its own clipping options; the smaller norm wins.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Clipping stops one unusual batch from changing the model too much.</para>
    /// </remarks>
    public double MaxGradNorm
    {
        get => _maxGradNorm ?? Published.MaxGradNorm;
        set => _maxGradNorm = value >= 0 && !double.IsInfinity(value) ? value
            : throw new ArgumentOutOfRangeException(nameof(MaxGradNorm), $"MaxGradNorm must be finite and not negative. Got: {value}");
    }

    /// <summary>
    /// Gets or sets the ONNX Runtime configuration options.
    /// </summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Gets or sets the learning rate for fine-tuning.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Transformer NER models use much lower learning rates than LSTM models because they
    /// are fine-tuning pre-trained weights rather than training from scratch.
    ///
    /// Recommended values:
    /// - <b>5e-5:</b> Standard for BERT/RoBERTa fine-tuning (original BERT paper)
    /// - <b>3e-5:</b> More conservative, lower risk of catastrophic forgetting
    /// - <b>2e-5:</b> For smaller datasets or when fine-tuning is unstable
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This must be much smaller than for LSTM models (0.00005 vs 0.001)
    /// because transformers have pre-trained weights that we want to adjust gently, not overwrite.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is not positive.</exception>
    public double LearningRate
    {
        get => _learningRate;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(LearningRate),
                    $"Learning rate must be positive. Got: {value}");
            _learningRate = value;
        }
    }
    private double _learningRate = 5e-5;

    /// <summary>
    /// Gets or sets the number of optimizer updates used to linearly warm the learning rate from zero.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Set this to zero to disable warmup. Transformer fine-tuning commonly warms the learning rate
    /// before applying the full rate; Template-NER's reference implementation uses Hugging Face's
    /// linear warmup/decay schedule.
    /// </para>
    /// <para>
    /// Warmup is ON by default (#2135). It used to default to zero, so every transformer NER model
    /// took raw AdamW steps straight from initialisation — the condition BERT-family fine-tuning
    /// uses warmup to avoid. The cost was measurable: LegalBERTNER's loss rose from 2.825676 after
    /// one step to 3.992393 after two and needed roughly thirty steps to recover, which is well
    /// past the budget a correctness probe can afford. Its sibling PromptNER already defaulted to
    /// a warmup of ten for the same reason.
    /// </para>
    /// </remarks>
    public int WarmupSteps
    {
        get => _warmupSteps;
        set
        {
            if (value < 0)
                throw new ArgumentOutOfRangeException(nameof(WarmupSteps),
                    $"Warmup steps cannot be negative. Got: {value}");
            _warmupSteps = value;
        }
    }
    /// <summary>
    /// Ten updates, matching the default PromptNER's paper-schedule factory already uses for this
    /// family. Zero still disables warmup, so the documented opt-out is unchanged.
    /// </summary>
    private int _warmupSteps = 10;

    /// <summary>
    /// Gets or sets the learning rate used for the first warmup update.
    /// </summary>
    /// <remarks>
    /// The default is zero, matching the standard transformer schedule. A very small positive
    /// value can be used when an execution backend requires the first optimizer update to be
    /// non-zero before it records training state.
    /// </remarks>
    public double WarmupInitialLearningRate
    {
        get => _warmupInitialLearningRate;
        set
        {
            if (value < 0)
                throw new ArgumentOutOfRangeException(nameof(WarmupInitialLearningRate),
                    $"Warmup initial learning rate cannot be negative. Got: {value}");
            _warmupInitialLearningRate = value;
        }
    }
    private double _warmupInitialLearningRate;

    /// <summary>
    /// Gets or sets the total number of optimizer updates in the linear warmup/decay schedule.
    /// </summary>
    /// <remarks>
    /// A value of zero keeps the learning rate constant after warmup. A positive value enables
    /// linear decay from <see cref="LearningRate"/> to <see cref="EndLearningRate"/>.
    /// </remarks>
    public int TotalTrainingSteps
    {
        get => _totalTrainingSteps;
        set
        {
            if (value < 0)
                throw new ArgumentOutOfRangeException(nameof(TotalTrainingSteps),
                    $"Total training steps cannot be negative. Got: {value}");
            _totalTrainingSteps = value;
        }
    }
    private int _totalTrainingSteps;

    /// <summary>
    /// Gets or sets the learning rate reached at the end of linear decay.
    /// </summary>
    public double EndLearningRate
    {
        get => _endLearningRate;
        set
        {
            if (value < 0)
                throw new ArgumentOutOfRangeException(nameof(EndLearningRate),
                    $"End learning rate cannot be negative. Got: {value}");
            _endLearningRate = value;
        }
    }
    private double _endLearningRate;

    /// <summary>
    /// Gets or sets the dropout rate for regularization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Applied in attention layers and feed-forward networks. BERT uses 0.1, which is lower
    /// than the 0.5 used in BiLSTM-CRF because transformer models are already heavily regularized
    /// by the pre-training objective.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The default of 0.1 follows the original BERT paper. Transformer
    /// models need less dropout because they're pre-trained on massive data.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when value is outside [0, 1].</exception>
    public double DropoutRate
    {
        get => _dropoutRate;
        set
        {
            if (value < 0 || value > 1)
                throw new ArgumentOutOfRangeException(nameof(DropoutRate),
                    $"Dropout rate must be between 0.0 and 1.0. Got: {value}");
            _dropoutRate = value;
        }
    }
    private double _dropoutRate = 0.1;

    #endregion
}
