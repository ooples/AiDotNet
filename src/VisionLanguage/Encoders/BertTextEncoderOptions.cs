namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// Configuration of <see cref="BertTextEncoder{T}"/>: where its tokenizer and weights come from and the encoder's shape.
/// The defaults are BERT-base (uncased) as UNINEXT uses it (<c>LANG_DIM</c> 768, 12 layers and heads,
/// <c>MAX_QUERY_LEN</c> 256).
/// </summary>
/// <remarks>
/// <para>
/// Nothing is downloaded. <see cref="TokenizerPath"/> and <see cref="WeightsPath"/> name local files; when
/// <see cref="TokenizerPath"/> is null the library's bundled bert-base-uncased vocabulary is used, and when
/// <see cref="WeightsPath"/> is null the encoder is <b>randomly initialized</b> (BERT's N(0, 0.02²) initialization from a
/// fixed seed): its features then carry no language knowledge until the weights are loaded.
/// </para>
/// <para>
/// <b>For Beginners:</b> Point <see cref="WeightsPath"/> at a downloaded <c>bert-base-uncased</c> checkpoint
/// (<c>model.safetensors</c> or <c>pytorch_model.bin</c>) to get real BERT features.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// using AiDotNet.VisionLanguage.Encoders;
///
/// var options = new BertTextEncoderOptions { MaxLength = 64 };
/// options.Validate();
/// var encoder = new BertTextEncoder&lt;float&gt;(options);
/// var embedding = encoder.EncodeText("a dog on the grass");
/// </code>
/// </example>
public class BertTextEncoderOptions
{
    /// <summary>
    /// The tokenizer: a Hugging Face tokenizer directory (<c>tokenizer.json</c> or <c>vocab.txt</c> inside) or a
    /// WordPiece <c>vocab.txt</c> file (uncased: lowercased, accents stripped); null uses the bundled bert-base-uncased
    /// vocabulary.
    /// </summary>
    public string? TokenizerPath { get; set; }

    /// <summary>
    /// A Hugging Face <c>BertModel</c> checkpoint (a <c>.safetensors</c> or PyTorch file, or a directory of safetensors
    /// shards); names may carry the <c>bert.</c> prefix of task checkpoints. A missing tensor or a shape that does not
    /// match <see cref="Hidden"/>, <see cref="Layers"/> and the tokenizer's vocabulary throws. Null leaves the encoder
    /// randomly initialized.
    /// </summary>
    public string? WeightsPath { get; set; }

    /// <summary>The hidden width (768 for BERT-base); the feed-forward width is four times it.</summary>
    public int Hidden { get; set; } = 768;

    /// <summary>The number of Transformer layers (12 for BERT-base).</summary>
    public int Layers { get; set; } = 12;

    /// <summary>The number of attention heads (12 for BERT-base); it must divide <see cref="Hidden"/>.</summary>
    public int Heads { get; set; } = 12;

    /// <summary>
    /// The token length every text is padded or truncated to, special tokens included (UNINEXT's <c>MAX_QUERY_LEN</c>,
    /// 256); at most BERT's 512 positions.
    /// </summary>
    public int MaxLength { get; set; } = 256;

    /// <summary>Checks the options: positive sizes, heads dividing the width, a length in [2, 512] and existing paths.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A size is out of range.</exception>
    /// <exception cref="ArgumentException">The heads do not divide the width.</exception>
    /// <exception cref="FileNotFoundException">A given path does not exist.</exception>
    public void Validate()
    {
        if (Hidden < 1) throw new ArgumentOutOfRangeException(nameof(Hidden), "The hidden width must be positive.");
        if (Layers < 1) throw new ArgumentOutOfRangeException(nameof(Layers), "BERT needs at least one layer.");
        if (Heads < 1) throw new ArgumentOutOfRangeException(nameof(Heads), "BERT needs at least one attention head.");
        if (Hidden % Heads != 0) throw new ArgumentException($"The {Heads} heads must divide the hidden width {Hidden}.", nameof(Heads));
        if (MaxLength < 2 || MaxLength > 512)
            throw new ArgumentOutOfRangeException(nameof(MaxLength), "The length holds [CLS] and [SEP] and at most BERT's 512 positions.");
        if (TokenizerPath is not null && !File.Exists(TokenizerPath) && !Directory.Exists(TokenizerPath))
            throw new FileNotFoundException($"The tokenizer {TokenizerPath} does not exist.", TokenizerPath);
        if (WeightsPath is not null && !File.Exists(WeightsPath) && !Directory.Exists(WeightsPath))
            throw new FileNotFoundException($"The BERT checkpoint {WeightsPath} does not exist.", WeightsPath);
    }
}
