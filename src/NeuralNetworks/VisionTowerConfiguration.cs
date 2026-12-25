namespace AiDotNet.NeuralNetworks;

/// <summary>The learned absolute position table of a vision transformer.</summary>
internal enum VisionPositions
{
    /// <summary>No position table (a tower with rotary positions).</summary>
    None,

    /// <summary>One row per patch (SigLIP).</summary>
    Patches,

    /// <summary>A first row for the class token, then one per patch (CLIP, ViT, DINOv2).</summary>
    ClassAndPatches,
}

/// <summary>How the position table is resized for an image whose patch grid is not the configured one.</summary>
internal enum VisionPositionResize
{
    /// <summary>PyTorch's bicubic interpolation (CLIP, SigLIP, and DINOv2 as Hugging Face runs it).</summary>
    Bicubic,

    /// <summary>Bicubic with sample points for a grid 0.1 patches larger, as the original DINO and DINOv2 code has it.</summary>
    BicubicOffset,

    /// <summary>Bicubic with antialiasing (DINOv2 with registers).</summary>
    BicubicAntialias,

    /// <summary>Bilinear with antialiasing (SigLIP 2).</summary>
    BilinearAntialias,
}

/// <summary>How axial rotary positions number the patches and pair the channels they turn.</summary>
internal enum VisionRotaryLayout
{
    /// <summary>Patch centres in [-1, 1] times 2π; channel k turns with channel k + half (DINOv3).</summary>
    Centered,

    /// <summary>Patch indices, scaled to <see cref="VisionTowerConfiguration.RotaryReferenceGrid"/>; neighbouring channels turn
    /// together (EVA-02).</summary>
    Indexed,
}

/// <summary>The activation of the feed-forward block.</summary>
internal enum VisionActivation
{
    /// <summary>x · Φ(x) (ViT, DINOv2).</summary>
    Gelu,

    /// <summary>GELU's tanh approximation (SigLIP).</summary>
    GeluTanh,

    /// <summary>x · sigmoid(1.702 x) (OpenAI's CLIP).</summary>
    QuickGelu,

    /// <summary>x · sigmoid(x), the gate of a SwiGLU block.</summary>
    Silu,
}

/// <summary>The image embedding a tower returns next to its tokens.</summary>
internal enum VisionPooling
{
    /// <summary>None.</summary>
    None,

    /// <summary>The class token after the final norm.</summary>
    ClassToken,

    /// <summary>The mean of the patch tokens after the final norm.</summary>
    Mean,

    /// <summary>SigLIP's head: a learned probe attends to the tokens, then a residual feed-forward block.</summary>
    AttentionHead,
}

/// <summary>The norm of the blocks and of the output.</summary>
internal enum VisionNorm
{
    /// <summary>LayerNorm.</summary>
    LayerNorm,

    /// <summary>RMSNorm (InternViT-6B).</summary>
    RmsNorm,
}

/// <summary>The published rule a tower's untrained weights are drawn by.</summary>
internal enum VisionInitialization
{
    /// <summary>Truncated N(0, <see cref="VisionTowerConfiguration.InitializerRange"/>²) for projections, tokens and
    /// positions, zero biases, registers and mask token (ViT, DINOv2).</summary>
    TruncatedNormal,

    /// <summary>CLIP's width- and depth-dependent normal distributions.</summary>
    Clip,

    /// <summary>The original DINOv2 code's: truncated N(0, 0.02²) projections and positions, N(0, 1e-6²) class and register
    /// tokens, a zero mask token, and PyTorch's default uniform patch projection.</summary>
    Dinov2,

    /// <summary>SigLIP's Xavier-uniform projections, N(0, 1/width) positions and LeCun-normal patch projection.</summary>
    Siglip,
}

/// <summary>The shape of a <see cref="VisionTower{T}"/>. The defaults are ViT-B/16 at 224 px.</summary>
internal sealed record VisionTowerConfiguration
{
    public int ImageHeight { get; init; } = 224;

    public int ImageWidth { get; init; } = 224;

    public int PatchSize { get; init; } = 16;

    public int Channels { get; init; } = 3;

    public int Hidden { get; init; } = 768;

    public int Layers { get; init; } = 12;

    public int Heads { get; init; } = 12;

    /// <summary>The feed-forward block's inner width (of each half, when gated).</summary>
    public int Intermediate { get; init; } = 3072;

    public bool PatchBias { get; init; } = true;

    public bool ClassToken { get; init; } = true;

    /// <summary>Learned tokens without a position between the class token and the patches.</summary>
    public int RegisterTokens { get; init; }

    /// <summary>A learned token that replaces masked patches (DINOv2's and DINOv3's pre-training).</summary>
    public bool MaskToken { get; init; }

    public VisionPositions Positions { get; init; } = VisionPositions.ClassAndPatches;

    public VisionPositionResize PositionResize { get; init; } = VisionPositionResize.Bicubic;

    /// <summary>The base of the axial rotary positions on the patch tokens' queries and keys (DINOv3 100, EVA-02 10000); null for
    /// none.</summary>
    public double? RotaryBase { get; init; }

    public VisionRotaryLayout RotaryLayout { get; init; } = VisionRotaryLayout.Centered;

    /// <summary>The patches per side the indexed rotary positions are scaled to (EVA-02's pre-training grid, 16); 0 leaves the
    /// indices as they are.</summary>
    public int RotaryReferenceGrid { get; init; }

    /// <summary>A norm between the embeddings and the first block (CLIP).</summary>
    public bool PreNorm { get; init; }

    /// <summary>A norm after the last block; InternViT has none.</summary>
    public bool FinalNorm { get; init; } = true;

    public VisionNorm Norm { get; init; } = VisionNorm.LayerNorm;

    public double NormEpsilon { get; init; } = 1e-6;

    /// <summary>Biases on the query, key and value projections.</summary>
    public bool QueryKeyValueBias { get; init; } = true;

    /// <summary>A bias on the key projection too, when the query and value have one (DINOv3 has none).</summary>
    public bool KeyBias { get; init; } = true;

    /// <summary>A norm on the queries and on the keys over the full width, before the heads are split (InternViT-6B).</summary>
    public bool QueryKeyNorm { get; init; }

    public VisionActivation Activation { get; init; } = VisionActivation.Gelu;

    /// <summary>A gated feed-forward block: down(activation(gate(x)) · up(x)).</summary>
    public bool GatedFeedForward { get; init; }

    /// <summary>A norm before the feed-forward block's last projection (EVA-02).</summary>
    public bool FeedForwardNorm { get; init; }

    /// <summary>The side, in patches, of the windows the blocks attend in; 0 for attention over the whole image. Windows need a
    /// tower without class and register tokens.</summary>
    public int WindowSize { get; init; }

    /// <summary>The blocks that attend over the whole image although there are windows.</summary>
    public IReadOnlyList<int> GlobalBlocks { get; init; } = Array.Empty<int>();

    /// <summary>The initial value of a learned scale per channel on each residual branch; null for no scale.</summary>
    public double? LayerScale { get; init; }

    /// <summary>The probability of dropping a residual branch for a sample during training.</summary>
    public double DropPathRate { get; init; }

    /// <summary>Whether the drop-path rate grows evenly from 0 in the first block to <see cref="DropPathRate"/> in the last (DINO,
    /// InternViT); otherwise every block has the same (DINOv2).</summary>
    public bool DropPathIncreases { get; init; }

    /// <summary>The dropout after the positions, after the attention's output projection, and after the feed-forward block's
    /// activation and last projection, during training.</summary>
    public double Dropout { get; init; }

    /// <summary>The dropout of the attention weights during training.</summary>
    public double AttentionDropout { get; init; }

    public VisionPooling Pooling { get; init; } = VisionPooling.ClassToken;

    /// <summary>The width of a bias-free projection of the pooled embedding; 0 for none.</summary>
    public int ProjectionDim { get; init; }

    public VisionInitialization Initialization { get; init; } = VisionInitialization.TruncatedNormal;

    /// <summary>The standard deviation of <see cref="VisionInitialization.TruncatedNormal"/>.</summary>
    public double InitializerRange { get; init; } = 0.02;

    /// <summary>The configured grid's rows.</summary>
    public int GridHeight => ImageHeight / PatchSize;

    /// <summary>The configured grid's columns.</summary>
    public int GridWidth => ImageWidth / PatchSize;

    /// <summary>The tokens before the patches: the class token, then the registers.</summary>
    public int PrefixTokens => (ClassToken ? 1 : 0) + RegisterTokens;

    /// <summary>The rows of the position table.</summary>
    public int PositionCount => Positions switch
    {
        VisionPositions.None => 0,
        VisionPositions.Patches => GridHeight * GridWidth,
        _ => GridHeight * GridWidth + 1,
    };

    /// <summary>Throws when the values do not describe a network.</summary>
    public void Validate()
    {
        void Require(bool holds, string message)
        {
            if (!holds) throw new ArgumentException(message);
        }
        Require(Channels > 0 && Hidden > 0 && Layers > 0 && Heads > 0 && Intermediate > 0 && PatchSize > 0,
            "The channels, width, depth, head count, feed-forward width and patch size must be positive.");
        Require(RegisterTokens >= 0 && ProjectionDim >= 0, "The register count and the projection width cannot be negative.");
        Require(Hidden % Heads == 0, $"The width {Hidden} must divide by the head count {Heads}.");
        Require(GridHeight > 0 && GridWidth > 0, "The image must hold at least one patch.");
        Require(ClassToken || Positions != VisionPositions.ClassAndPatches, "A position for the class token needs the class token.");
        Require(ClassToken || Pooling != VisionPooling.ClassToken, "Pooling by the class token needs the class token.");
        Require(ProjectionDim == 0 || Pooling != VisionPooling.None, "A projection needs a pooled embedding.");
        Require(RotaryBase is null || Hidden / Heads % 4 == 0, "Axial rotary positions need a head width that divides by 4.");
        Require(RotaryReferenceGrid >= 0 && WindowSize >= 0, "The rotary reference grid and the window size cannot be negative.");
        Require(WindowSize == 0 || PrefixTokens == 0, "Windowed attention needs a tower without class and register tokens.");
        Require(GlobalBlocks.All(i => i >= 0 && i < Layers), "The global blocks must be among the tower's blocks.");
        Require(DropPathRate >= 0 && DropPathRate < 1, "The drop-path rate must be in [0, 1).");
        Require(Dropout >= 0 && Dropout < 1 && AttentionDropout >= 0 && AttentionDropout < 1, "The dropout rates must be in [0, 1).");
    }
}
