namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Which patches <see cref="iBOT{T}"/> hides.</summary>
public enum PatchMaskShape
{
    /// <summary>Rectangles of patches, as published.</summary>
    Block,

    /// <summary>Single patches anywhere.</summary>
    Random,
}

/// <summary>Settings that only <see cref="iBOT{T}"/> has; it reads <see cref="DINOConfig"/> too. A value left at null takes the published one.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> They say which patches are hidden and how much guessing them counts.</para>
/// </remarks>
public class IBOTConfig
{
    /// <summary>Gets or sets the share of patches that are hidden. Default: 0.3.</summary>
    public double? MaskRatio { get; set; }

    /// <summary>Gets or sets how far that share varies from image to image, up and down. Default: 0.</summary>
    public double? MaskRatioSpread { get; set; }

    /// <summary>Gets or sets how often an image has hidden patches at all. Default: 1.</summary>
    public double? MaskProbability { get; set; }

    /// <summary>Gets or sets whether whole blocks or single patches are hidden. Default: blocks.</summary>
    public PatchMaskShape? MaskShape { get; set; }

    /// <summary>Gets or sets the epoch from which patches are hidden. Default: 0.</summary>
    public int? MaskStartEpoch { get; set; }

    /// <summary>Gets or sets the teacher's temperature for patches at the start. Default: 0.04.</summary>
    public double? TeacherPatchTemperatureStart { get; set; }

    /// <summary>Gets or sets the teacher's temperature for patches after its warmup. Default: 0.07.</summary>
    public double? TeacherPatchTemperatureEnd { get; set; }

    /// <summary>Gets or sets the momentum of the centre for patches. Default: 0.9.</summary>
    public double? PatchCenterMomentum { get; set; }

    /// <summary>Gets or sets the weight of the loss for whole images. Default: 1.</summary>
    public double? ClassLossWeight { get; set; }

    /// <summary>Gets or sets the weight of the loss for hidden patches. Default: 1.</summary>
    public double? PatchLossWeight { get; set; }

    /// <summary>Gets or sets the number of outputs for patches. Default: as many as for images.</summary>
    public int? PatchOutputDimension { get; set; }

    /// <summary>Gets or sets whether the student uses one last layer for images and patches. Default: false.</summary>
    public bool? ShareStudentHead { get; set; }

    /// <summary>Gets or sets whether the teacher does. Default: true.</summary>
    public bool? ShareTeacherHead { get; set; }

    /// <summary>Gets the settings that were set, as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        if (MaskRatio.HasValue) config["maskRatio"] = MaskRatio.Value;
        if (MaskRatioSpread.HasValue) config["maskRatioSpread"] = MaskRatioSpread.Value;
        if (MaskProbability.HasValue) config["maskProbability"] = MaskProbability.Value;
        if (MaskShape.HasValue) config["maskShape"] = MaskShape.Value.ToString();
        if (MaskStartEpoch.HasValue) config["maskStartEpoch"] = MaskStartEpoch.Value;
        if (TeacherPatchTemperatureStart.HasValue) config["teacherPatchTemperatureStart"] = TeacherPatchTemperatureStart.Value;
        if (TeacherPatchTemperatureEnd.HasValue) config["teacherPatchTemperatureEnd"] = TeacherPatchTemperatureEnd.Value;
        if (PatchCenterMomentum.HasValue) config["patchCenterMomentum"] = PatchCenterMomentum.Value;
        if (ClassLossWeight.HasValue) config["classLossWeight"] = ClassLossWeight.Value;
        if (PatchLossWeight.HasValue) config["patchLossWeight"] = PatchLossWeight.Value;
        if (PatchOutputDimension.HasValue) config["patchOutputDimension"] = PatchOutputDimension.Value;
        if (ShareStudentHead.HasValue) config["shareStudentHead"] = ShareStudentHead.Value;
        if (ShareTeacherHead.HasValue) config["shareTeacherHead"] = ShareTeacherHead.Value;
        return config;
    }

    /// <summary>Creates a copy of these settings.</summary>
    public IBOTConfig Clone() => (IBOTConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        SelfSupervisedLearningConfig<double>.RequirePositive(TeacherPatchTemperatureStart, nameof(TeacherPatchTemperatureStart));
        SelfSupervisedLearningConfig<double>.RequirePositive(TeacherPatchTemperatureEnd, nameof(TeacherPatchTemperatureEnd));
        SelfSupervisedLearningConfig<double>.RequirePositive(PatchOutputDimension, nameof(PatchOutputDimension));
        SelfSupervisedLearningConfig<double>.RequireNotNegative(MaskStartEpoch, nameof(MaskStartEpoch));
        SelfSupervisedLearningConfig<double>.RequireNotNegative(ClassLossWeight, nameof(ClassLossWeight));
        SelfSupervisedLearningConfig<double>.RequireNotNegative(PatchLossWeight, nameof(PatchLossWeight));
        if (MaskRatio is { } givenMaskRatio && !(givenMaskRatio >= 0 && givenMaskRatio <= 1))
            throw new ArgumentOutOfRangeException(nameof(MaskRatio), givenMaskRatio, "The value must be from 0 to 1.");
        if (MaskRatioSpread is { } givenMaskRatioSpread && !(givenMaskRatioSpread >= 0 && givenMaskRatioSpread <= 1))
            throw new ArgumentOutOfRangeException(nameof(MaskRatioSpread), givenMaskRatioSpread, "The value must be from 0 to 1.");
        if (MaskProbability is { } givenMaskProbability && !(givenMaskProbability >= 0 && givenMaskProbability <= 1))
            throw new ArgumentOutOfRangeException(nameof(MaskProbability), givenMaskProbability, "The value must be from 0 to 1.");
        if (PatchCenterMomentum is { } givenPatchCenterMomentum && !(givenPatchCenterMomentum >= 0 && givenPatchCenterMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(PatchCenterMomentum), givenPatchCenterMomentum, "The value must be from 0 to 1.");
        double ratio = MaskRatio ?? 0.3, spread = MaskRatioSpread ?? 0;
        if (spread > ratio || ratio + spread > 1)
            throw new ArgumentException($"A mask ratio of {ratio} cannot vary by {spread}.", nameof(MaskRatioSpread));
    }
}
