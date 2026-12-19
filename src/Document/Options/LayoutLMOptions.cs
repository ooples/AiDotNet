using AiDotNet.Models.Options;

namespace AiDotNet.Document.Options;

/// <summary>
/// Configuration options for the LayoutLM document model.
/// </summary>
public class LayoutLMOptions : DocumentNeuralNetworkOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="LayoutLMOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// Carried over unchanged. Whether each matches the published paper is verified, and
    /// corrected where it does not, in a later phase of issue #2090.
    /// </para>
    /// </remarks>
    public LayoutLMOptions()
    {
        NumClasses = 7;
        MaxSequenceLength = 512;
        HiddenDim = 768;
        NumLayers = 12;
        NumHeads = 12;
        VocabSize = 30522;
        MaxPosition2D = 1024;
    }


    /// <summary>
    /// Gets or sets the max position2 d.
    /// </summary>
    public int MaxPosition2D { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
    }

    /// <summary>
    /// Gets or sets whether token input whose last axis is 5 is packed layout rows
    /// <c>(tokenId, x0, y0, x1, y1)</c>: <c>[seq, 5]</c> or <c>[batch, seq, 5]</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The shape cannot tell these apart from a batch of five-token sequences (<c>[batch, 5]</c>) or from a page
    /// image five pixels wide (<c>[channels, height, 5]</c>), so the representation is stated here. When
    /// <c>true</c> (the default, the layout family's packed-row convention), such input is split into token IDs
    /// and boxes. When <c>false</c>, rank-1/2 input is always token IDs and rank-3 input is always a page image.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this on if you pass each word as one row of its token ID and its four box
    /// coordinates. Turn it off if you pass plain token IDs and a sequence may be exactly five tokens long.</para>
    /// </remarks>
    public bool PackedLayoutRows { get; set; } = true;
}
