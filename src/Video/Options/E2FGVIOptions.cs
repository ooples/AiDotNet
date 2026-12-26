using AiDotNet.Models.Options;

namespace AiDotNet.Video.Options;

/// <summary>
/// Configuration options for the E2FGVI video inpainting model.
/// </summary>
public class E2FGVIOptions : VideoHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="E2FGVIOptions"/> class carrying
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
    public E2FGVIOptions()
    {
        NumFeatures = 128;
    }

    /// <summary>
    /// The pretrained SPyNet that the flow completion loss compares with, or null to train without that loss.
    /// </summary>
    /// <remarks>
    /// <para>The release trains with <c>spynet_20210409-c6c1bd09.pth</c>, published at
    /// <c>https://download.openmmlab.com/mmediting/restorers/basicvsr/spynet_20210409-c6c1bd09.pth</c>. The file is read at the
    /// first training step; nothing is downloaded. Saved models carry its weights along.</para>
    /// <para><b>For Beginners:</b> This network already knows how things move between two frames. With it, the model learns
    /// to fill in motion inside a hole as well as pixels. Download the file and give its path here.</para>
    /// </remarks>
    public string? FlowTeacherWeightsPath { get; set; }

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
}
