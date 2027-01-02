namespace AiDotNet.TextToSpeech.CodecBased;

/// <summary>
/// Options for codec TTS models that predict tokens from codebooks of a fixed size.
/// </summary>
/// <remarks>
/// <para>
/// It adds <see cref="CodebookSize"/> to <see cref="CodecTtsOptions"/>. A model without a codebook, such as OpenVoice V2,
/// derives its options from <see cref="CodecTtsOptions"/> instead, so it has no codebook size that it would ignore.
/// </para>
/// <para><b>For Beginners:</b> These options configure a codec-based TTS model. Default values follow the original paper settings.</para>
/// </remarks>
public class CodebookTtsOptions : CodecTtsOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public CodebookTtsOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public CodebookTtsOptions(CodebookTtsOptions other)
        : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        CodebookSize = other.CodebookSize;
    }

    /// <summary>Gets or sets the codebook vocabulary size.</summary>
    [AiDotNet.Attributes.NotScaled("the codec's codes per codebook, which it must equal")]
    public virtual int CodebookSize { get; set; } = 1024;
}
