using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// Configuration options for YOLO26-Seg instance segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the YOLO26Seg model. Default values follow the original paper settings.</para>
/// </remarks>
public class YOLO26SegOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public YOLO26SegOptions()
    {
        NumClasses = 80;
        DropRate = 0;
        ModelSize = YOLO26SegModelSize.N;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public YOLO26SegOptions(YOLO26SegOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        TrainingEpochs = other.TrainingEpochs;
        StepsPerEpoch = other.StepsPerEpoch;
    }

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>YOLO26SegModelSize.N</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Most of these models were published in several sizes that
    /// trade accuracy against speed and memory. Picking a variant selects the widths and
    /// depths the paper reports for it; it is not a hint, it changes the network that gets
    /// built.
    /// </para>
    /// <para>
    /// Declared here rather than on <see cref="SegmentationModelOptions"/> because each
    /// model names its own variants with its own enum, so there is no shared type to
    /// declare.
    /// </para>
    /// </remarks>
    public YOLO26SegModelSize ModelSize { get; set; }

    /// <summary>
    /// Gets or sets the number of epochs the training loss schedules its two heads over.
    /// Default: <c>100</c> (ultralytics' <c>epochs</c>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> YOLO26 trains two prediction heads together. At first the training loss is
    /// 0.8 times the loss of the head that matches several predictions to each object, plus 0.2 times the loss
    /// of the head that matches exactly one. After each epoch the first weight falls linearly, reaching 0.1 at
    /// the last epoch, so training ends focused on the one-to-one head that the model predicts with. Set this
    /// to the number of epochs you train for.
    /// </para>
    /// </remarks>
    public int TrainingEpochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets how many <c>TrainInstances</c> steps make one epoch of the loss schedule.
    /// Default: <c>1</c> (each step counts as an epoch).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Set this to the number of batches in your dataset so that the loss weights change
    /// once per pass over the data, as in ultralytics. The model counts its training steps and saves the count
    /// with its other state.
    /// </para>
    /// </remarks>
    public int StepsPerEpoch { get; set; } = 1;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or when
    /// <see cref="TrainingEpochs"/> or <see cref="StepsPerEpoch"/> is not positive.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (TrainingEpochs <= 0)
            throw new ArgumentException($"TrainingEpochs must be positive (was {TrainingEpochs}).", nameof(TrainingEpochs));
        if (StepsPerEpoch <= 0)
            throw new ArgumentException($"StepsPerEpoch must be positive (was {StepsPerEpoch}).", nameof(StepsPerEpoch));
    }
}
