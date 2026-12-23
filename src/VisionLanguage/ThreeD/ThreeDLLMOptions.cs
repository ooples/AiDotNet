using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>Options for 3D-LLM (Hong et al. 2023). The defaults are the published model with Flan-T5-XL.</summary>
/// <remarks><b>For Beginners:</b> Set <see cref="Pretrained"/> and <see cref="TextModel"/> to use the published model. Smaller numbers
/// build a smaller model with random weights.</remarks>
[DimensionDivisibility(nameof(QueryDim), nameof(QueryHeads))]
public class ThreeDLLMOptions : ModelOptions
{
    private const string Code = "The released blip2_t5.py with google/flan-t5-xl";
    private const string Inference = "The released inference.py: greedy, 50 tokens, a repetition penalty of 1.5";
    private const string Training = "Hong et al. 2023, section 4: AdamW with a weight decay of 0.05, a warmup of 1K steps to 1e-5 and a cosine decay to 0";

    /// <summary>Initializes a new instance with default values.</summary>
    public ThreeDLLMOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public ThreeDLLMOptions(ThreeDLLMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Pretrained = other.Pretrained;
        WeightsFile = other.WeightsFile;
        TextModel = other.TextModel;
        Tokenizer = other.Tokenizer;
        MaxPoints = other.MaxPoints;
        GridSize = other.GridSize;
        PositionScale = other.PositionScale;
        FeatureDim = other.FeatureDim;
        NumQueries = other.NumQueries;
        QueryDim = other.QueryDim;
        QueryLayers = other.QueryLayers;
        QueryHeads = other.QueryHeads;
        QueryFeedForwardDim = other.QueryFeedForwardDim;
        CrossAttentionFrequency = other.CrossAttentionFrequency;
        QueryDropoutRate = other.QueryDropoutRate;
        LocationTokens = other.LocationTokens;
        VocabSize = other.VocabSize;
        DecoderDim = other.DecoderDim;
        KeyValueDim = other.KeyValueDim;
        NumHeads = other.NumHeads;
        FeedForwardDim = other.FeedForwardDim;
        NumEncoderLayers = other.NumEncoderLayers;
        NumDecoderLayers = other.NumDecoderLayers;
        DropoutRate = other.DropoutRate;
        MaxQuestionWords = other.MaxQuestionWords;
        MaxQuestionTokens = other.MaxQuestionTokens;
        MaxAnswerTokens = other.MaxAnswerTokens;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        WarmupSteps = other.WarmupSteps;
        MaxGradNorm = other.MaxGradNorm;
        MaxGenerationLength = other.MaxGenerationLength;
        RepetitionPenalty = other.RepetitionPenalty;
        BeamCount = other.BeamCount;
    }

    /// <summary>
    /// Gets or sets where the trained weights are: a folder with one of the authors' files, which they publish on Google Drive (link in
    /// the README of github.com/UMass-Embodied-AGI/3D-LLM), or BLIP-2's <c>blip2_pretrained_flant5xl.pth</c>, from which they started
    /// training. The files hold what training changes; the rest comes from <see cref="TextModel"/>. Default: null.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>Gets or sets the name of the weight file in <see cref="Pretrained"/>, such as a fine-tuned model's. Default: null, which
    /// looks for <c>pretrain_blip2_sam_flant5xl_v2.pth</c>, its first version, and BLIP-2's.</summary>
    public string? WeightsFile { get; set; }

    /// <summary>Gets or sets the published language model, which gives the tokenizer and the weights <see cref="Pretrained"/> does not hold:
    /// <c>PretrainedSource.HuggingFace("google/flan-t5-xl")</c>. Default: null.</summary>
    public PretrainedSource? TextModel { get; set; }

    /// <summary>Gets or sets the tokenizer, used instead of the one of <see cref="TextModel"/>. The location tokens are added to it.
    /// Default: null.</summary>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>Gets or sets the points of a scene in training. Of a larger scene as many are drawn anew at each step; a smaller one is filled
    /// up with empty points, also when it is asked about. Questions read every point of a larger scene.</summary>
    [PaperDefault(5000, Source = "The released threedvqa_datasets.py: 5000 points, drawn at random or filled up with zeros")]
    public int MaxPoints { get; set; } = 5000;

    /// <summary>Gets or sets how many places a point can have along each axis.</summary>
    [PaperDefault(256, Source = Code)]
    public int GridSize { get; set; } = 256;

    /// <summary>Gets or sets what the places' encoding is multiplied by before it is added to the features.</summary>
    [PaperDefault(0.01, Source = Code)]
    public double PositionScale { get; set; } = 0.01;

    /// <summary>Gets or sets the width of a point's features (EVA-CLIP ViT-g's).</summary>
    [PaperDefault(1408, Source = Code)]
    public int FeatureDim { get; set; } = 1408;

    /// <summary>Gets or sets the number of queries.</summary>
    [PaperDefault(32, Source = Code)]
    public int NumQueries { get; set; } = 32;

    /// <summary>Gets or sets the querying transformer's width (BERT-base's).</summary>
    public int QueryDim { get; set; } = 768;

    /// <summary>Gets or sets the number of the querying transformer's layers (BERT-base's).</summary>
    public int QueryLayers { get; set; } = 12;

    /// <summary>Gets or sets the number of the querying transformer's attention heads (BERT-base's).</summary>
    public int QueryHeads { get; set; } = 12;

    /// <summary>Gets or sets the width of the querying transformer's feed-forward layers (BERT-base's).</summary>
    public int QueryFeedForwardDim { get; set; } = 3072;

    /// <summary>Gets or sets after how many of its layers the querying transformer reads the features again.</summary>
    [PaperDefault(2, Source = "BLIP-2's released blip2.py: cross_attention_freq")]
    public int CrossAttentionFrequency { get; set; } = 2;

    /// <summary>Gets or sets the querying transformer's dropout (BERT-base's).</summary>
    public double QueryDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the number of location tokens <c>&lt;loc0&gt;</c>, <c>&lt;loc1&gt;</c>, … that are added to the tokenizer. Questions
    /// and answers can hold them.</summary>
    [PaperDefault(32768, Source = Code)]
    public int LocationTokens { get; set; } = 32768;

    /// <summary>Gets or sets the number of tokens, location tokens included; those are the last ones. Flan-T5's tokenizer has 32,100.</summary>
    [PaperDefault(64868, Source = "The released blip2_t5.py: Flan-T5's 32100 tokens and 32768 location tokens")]
    public int VocabSize { get; set; } = 64868;

    /// <summary>Gets or sets the language model's width (Flan-T5-XL's, as the next six).</summary>
    [PaperDefault(2048, Source = Code)]
    public int DecoderDim { get; set; } = 2048;

    /// <summary>Gets or sets the width of one attention head of the language model.</summary>
    [PaperDefault(64, Source = Code)]
    public int KeyValueDim { get; set; } = 64;

    /// <summary>Gets or sets the number of the language model's attention heads.</summary>
    [PaperDefault(32, Source = Code)]
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the width of the language model's feed-forward layers.</summary>
    [PaperDefault(5120, Source = Code)]
    public int FeedForwardDim { get; set; } = 5120;

    /// <summary>Gets or sets the number of layers of the half of the language model that reads.</summary>
    [PaperDefault(24, Source = Code)]
    public int NumEncoderLayers { get; set; } = 24;

    /// <summary>Gets or sets the number of layers of the half of the language model that writes.</summary>
    [PaperDefault(24, Source = Code)]
    public int NumDecoderLayers { get; set; } = 24;

    /// <summary>Gets or sets the language model's dropout, which the authors leave on in training although most of its weights are
    /// frozen.</summary>
    [PaperDefault(0.1, Source = Code)]
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the most words of a question; the rest is cut.</summary>
    [PaperDefault(50, Source = "The released processor blip_question: max_words")]
    public int MaxQuestionWords { get; set; } = 50;

    /// <summary>Gets or sets the most tokens of a question in training, its end token included.</summary>
    [PaperDefault(400, Source = Code)]
    public int MaxQuestionTokens { get; set; } = 400;

    /// <summary>Gets or sets the most tokens of an answer in training, its end token included.</summary>
    [PaperDefault(300, Source = Code)]
    public int MaxAnswerTokens { get; set; } = 300;

    /// <summary>Gets or sets the learning rate after the warmup. The released configurations use 1e-4 and end at 1e-5.</summary>
    [PaperDefault(1e-5, Source = Training)]
    public double LearningRate { get; set; } = 1e-5;

    /// <summary>Gets or sets AdamW's weight decay. Biases and normalization layers do not decay.</summary>
    [PaperDefault(0.05, Source = Training)]
    public double WeightDecay { get; set; } = 0.05;

    /// <summary>Gets or sets the number of steps over which the learning rate rises.</summary>
    [PaperDefault(1000, Source = Training)]
    public int WarmupSteps { get; set; } = 1000;

    /// <summary>Gets or sets the limit of the gradient's norm; 0 for none, as in the released training.</summary>
    [PaperDefault(0, Source = "The released training code, which does not clip gradients")]
    public double MaxGradNorm { get; set; }

    /// <summary>Gets or sets the most tokens an answer has.</summary>
    [PaperDefault(50, Source = Inference)]
    public int MaxGenerationLength { get; set; } = 50;

    /// <summary>Gets or sets how much less likely a token gets that the answer already has; 1 changes nothing.</summary>
    [PaperDefault(1.5, Source = Inference)]
    public double RepetitionPenalty { get; set; } = 1.5;

    /// <summary>Gets or sets the number of beams.</summary>
    [PaperDefault(1, Source = Inference)]
    public int BeamCount { get; set; } = 1;
}
