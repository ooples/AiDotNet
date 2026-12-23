using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>Options for GPT4Point (Qi et al. 2024). The defaults are the published model with OPT-2.7b.</summary>
/// <remarks><b>For Beginners:</b> Set <see cref="Pretrained"/> and <see cref="TextModel"/> to use the published model. Smaller numbers
/// build a smaller model with random weights.</remarks>
[DimensionDivisibility(nameof(PointEncoderDim), nameof(PointEncoderHeads))]
[DimensionDivisibility(nameof(QueryDim), nameof(QueryHeads))]
[DimensionDivisibility(nameof(DecoderDim), nameof(NumHeads))]
public class GPT4PointOptions : ModelOptions
{
    private const string Training = "Qi et al. 2024, section 5.1: a learning rate of 1e-4 and a weight decay of 0.05";
    private const string Points = "Qi et al. 2024, section 5.1: Point-BERT on 8,192 points; its sizes are the released configuration's";
    private const string Release = "The released configuration gpt4point_caption_opt2.7b.yaml";
    private const string Evaluation = "The released configuration captioning3d_cap3d_opt2.7b_eval.yaml: 5 beams, 8 to 30 tokens";

    /// <summary>Initializes a new instance with default values.</summary>
    public GPT4PointOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public GPT4PointOptions(GPT4PointOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Stage = other.Stage;
        Pretrained = other.Pretrained;
        PointEncoder = other.PointEncoder;
        TextModel = other.TextModel;
        Tokenizer = other.Tokenizer;
        EncodeColor = other.EncodeColor;
        MaxPoints = other.MaxPoints;
        PointGroups = other.PointGroups;
        PointGroupSize = other.PointGroupSize;
        PointGroupDim = other.PointGroupDim;
        PointEncoderDim = other.PointEncoderDim;
        PointEncoderLayers = other.PointEncoderLayers;
        PointEncoderHeads = other.PointEncoderHeads;
        FeatureDim = other.FeatureDim;
        NumQueries = other.NumQueries;
        QueryDim = other.QueryDim;
        QueryLayers = other.QueryLayers;
        QueryHeads = other.QueryHeads;
        QueryFeedForwardDim = other.QueryFeedForwardDim;
        CrossAttentionFrequency = other.CrossAttentionFrequency;
        QueryDropoutRate = other.QueryDropoutRate;
        TextVocabSize = other.TextVocabSize;
        EmbeddingDim = other.EmbeddingDim;
        VocabSize = other.VocabSize;
        DecoderDim = other.DecoderDim;
        NumDecoderLayers = other.NumDecoderLayers;
        NumHeads = other.NumHeads;
        FeedForwardDim = other.FeedForwardDim;
        MaxSequenceLength = other.MaxSequenceLength;
        DropoutRate = other.DropoutRate;
        MaxTextLength = other.MaxTextLength;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        WarmupSteps = other.WarmupSteps;
        MaxGradNorm = other.MaxGradNorm;
        MaxGenerationLength = other.MaxGenerationLength;
        MinGenerationLength = other.MinGenerationLength;
        BeamCount = other.BeamCount;
    }

    /// <summary>Gets or sets which of the paper's two stages to build. Default: the one that writes text.</summary>
    public GPT4PointStage Stage { get; set; } = GPT4PointStage.Understanding;

    /// <summary>
    /// Gets or sets where the trained weights are: <c>PretrainedSource.HuggingFace("alexzyqi/GPT4Point")</c> or a folder. The second
    /// stage reads <c>gpt4point_pretrain_stage2_opt2.7b.pth</c>, or starts from <c>gpt4point_pretrain_stage1_cap3d.pth</c>; the first
    /// reads the latter, or starts from BLIP-2's <c>blip2_pretrained.pth</c> as the authors do. The authors published only the second
    /// stage's file. Default: null.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>Gets or sets where the point encoder's <c>point_encoder_pointbert_wcolor.pth</c> is. Default: null, beside the
    /// weights of <see cref="Pretrained"/>.</summary>
    public PretrainedSource? PointEncoder { get; set; }

    /// <summary>
    /// Gets or sets the published text model of the stage, which gives the tokenizer and the weights <see cref="Pretrained"/> does not
    /// hold: <c>PretrainedSource.HuggingFace("facebook/opt-2.7b")</c> for the second stage, <c>"bert-base-uncased"</c> for the first.
    /// These models have licences of their own; OPT's does not allow commercial use. Default: null.
    /// </summary>
    public PretrainedSource? TextModel { get; set; }

    /// <summary>Gets or sets the stage's tokenizer, used instead of the one of <see cref="TextModel"/>. Default: null.</summary>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>
    /// Gets or sets whether the point encoder reads the points' colors. The published encoder does not: its code takes the position a
    /// second time where the color was meant, and its weights were trained that way. Set this only for an encoder trained on colors.
    /// </summary>
    [PaperDefault(false, Source = "The released point_encoder_with_color.py, class Group")]
    public bool EncodeColor { get; set; }

    /// <summary>Gets or sets the most points of a cloud; of more, the most spread out are kept.</summary>
    [PaperDefault(8192, Source = Points)]
    public int MaxPoints { get; set; } = 8192;

    /// <summary>Gets or sets the number of groups the points are divided into.</summary>
    [PaperDefault(512, Source = Points)]
    public int PointGroups { get; set; } = 512;

    /// <summary>Gets or sets the points of a group.</summary>
    [PaperDefault(32, Source = Points)]
    public int PointGroupSize { get; set; } = 32;

    /// <summary>Gets or sets the width of a group's embedding.</summary>
    [PaperDefault(256, Source = Points)]
    public int PointGroupDim { get; set; } = 256;

    /// <summary>Gets or sets the point encoder's width.</summary>
    [PaperDefault(384, Source = Points)]
    public int PointEncoderDim { get; set; } = 384;

    /// <summary>Gets or sets the number of the point encoder's layers.</summary>
    [PaperDefault(12, Source = Points)]
    public int PointEncoderLayers { get; set; } = 12;

    /// <summary>Gets or sets the number of the point encoder's attention heads.</summary>
    [PaperDefault(6, Source = Points)]
    public int PointEncoderHeads { get; set; } = 6;

    /// <summary>Gets or sets the width the point features are projected to for the queries.</summary>
    [PaperDefault(1408, Source = "The released gpt4point_opt.py: pc_projection")]
    public int FeatureDim { get; set; } = 1408;

    /// <summary>Gets or sets the number of queries.</summary>
    [PaperDefault(32, Source = Release)]
    public int NumQueries { get; set; } = 32;

    /// <summary>Gets or sets the querying transformer's width (BERT-base's).</summary>
    public int QueryDim { get; set; } = 768;

    /// <summary>Gets or sets the number of the querying transformer's layers (BERT-base's).</summary>
    public int QueryLayers { get; set; } = 12;

    /// <summary>Gets or sets the number of the querying transformer's attention heads (BERT-base's).</summary>
    public int QueryHeads { get; set; } = 12;

    /// <summary>Gets or sets the width of the querying transformer's feed-forward layers (BERT-base's).</summary>
    public int QueryFeedForwardDim { get; set; } = 3072;

    /// <summary>Gets or sets every how many layers the queries read the point features.</summary>
    [PaperDefault(2, Source = "The released gpt4point_qformer.py: cross_attention_freq")]
    public int CrossAttentionFrequency { get; set; } = 2;

    /// <summary>Gets or sets the querying transformer's dropout (BERT-base's).</summary>
    public double QueryDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the first stage's text vocabulary: BERT's 30,522 tokens and <c>[DEC]</c>, which begins a
    /// caption.</summary>
    public int TextVocabSize { get; set; } = 30523;

    /// <summary>Gets or sets the width of the first stage's comparable embeddings.</summary>
    [PaperDefault(256, Source = "The released gpt4point_qformer.py: embed_dim")]
    public int EmbeddingDim { get; set; } = 256;

    /// <summary>Gets or sets the language model's vocabulary (OPT's).</summary>
    public int VocabSize { get; set; } = 50272;

    /// <summary>Gets or sets the language model's width (OPT-2.7b's; OPT-6.7b has 4096).</summary>
    public int DecoderDim { get; set; } = 2560;

    /// <summary>Gets or sets the number of the language model's layers.</summary>
    public int NumDecoderLayers { get; set; } = 32;

    /// <summary>Gets or sets the number of the language model's attention heads.</summary>
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the width of the language model's feed-forward layers.</summary>
    public int FeedForwardDim { get; set; } = 10240;

    /// <summary>Gets or sets the most positions the language model reads.</summary>
    public int MaxSequenceLength { get; set; } = 2048;

    /// <summary>Gets or sets the language model's dropout (OPT's), which the authors leave on in training although its weights are
    /// frozen.</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the most tokens of a caption in training; the rest is cut.</summary>
    [PaperDefault(32, Source = "The released gpt4point_opt.py and gpt4point_qformer.py: max_txt_len")]
    public int MaxTextLength { get; set; } = 32;

    /// <summary>Gets or sets the learning rate.</summary>
    [PaperDefault(1e-4, Source = Training)]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets AdamW's weight decay. Biases and normalization layers do not decay.</summary>
    [PaperDefault(0.05, Source = Training)]
    public double WeightDecay { get; set; } = 0.05;

    /// <summary>Gets or sets the number of steps over which the learning rate rises; null for the stage's: 5,000 for the first and
    /// 2,000 for the second.</summary>
    public int? WarmupSteps { get; set; }

    /// <summary>Gets or sets the limit of the gradient's norm; 0 for none, as in the released training.</summary>
    [PaperDefault(0, Source = "The released training code, which does not clip gradients")]
    public double MaxGradNorm { get; set; }

    /// <summary>Gets or sets the most tokens an answer has.</summary>
    [PaperDefault(30, Source = Evaluation)]
    public int MaxGenerationLength { get; set; } = 30;

    /// <summary>Gets or sets the fewest tokens an answer has.</summary>
    [PaperDefault(8, Source = Evaluation)]
    public int MinGenerationLength { get; set; } = 8;

    /// <summary>Gets or sets the number of beams.</summary>
    [PaperDefault(5, Source = Evaluation)]
    public int BeamCount { get; set; } = 5;
}
