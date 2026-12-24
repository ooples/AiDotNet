namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Settings of <see cref="DINO{T}"/>, also read by <see cref="iBOT{T}"/>. A value left at null takes the published one.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> Lower temperatures make answers more decided; the teacher's must be below the student's.</para>
/// </remarks>
public class DINOConfig
{
    /// <summary>Gets or sets the student's temperature; <see cref="SelfSupervisedLearningConfig{T}.Temperature"/> comes first. Default: 0.1.</summary>
    public double? StudentTemperature { get; set; }

    /// <summary>Gets or sets the teacher's temperature at the start. Default: 0.04.</summary>
    public double? TeacherTemperatureStart { get; set; }

    /// <summary>Gets or sets the teacher's temperature after its warmup. Default: the one at the start.</summary>
    public double? TeacherTemperatureEnd { get; set; }

    /// <summary>Gets or sets the epochs over which the teacher's temperatures rise. Default: 0, and 30 in iBOT.</summary>
    public int? TeacherTemperatureWarmupEpochs { get; set; }

    /// <summary>Gets or sets the momentum of the centre. Default: 0.9.</summary>
    public double? CenterMomentum { get; set; }

    /// <summary>Gets or sets the momentum of the teacher at the start. Default: 0.996.</summary>
    public double? BaseMomentum { get; set; }

    /// <summary>Gets or sets the momentum of the teacher at the end, reached along a cosine. Default: 1.</summary>
    public double? FinalMomentum { get; set; }

    /// <summary>Gets or sets the number of small crops. Default: 8, and 0 in iBOT.</summary>
    public int? NumLocalCrops { get; set; }

    /// <summary>Gets or sets the height and width of the small crops, 96 in the paper. The encoder must accept that size. Default: the size of the image.</summary>
    public int? LocalCropSize { get; set; }

    /// <summary>Gets or sets the width of the head before its last layer. Default: 256.</summary>
    public int? BottleneckDimension { get; set; }

    /// <summary>Gets or sets whether the head uses batch normalization, meant for convolutional encoders. Default: false.</summary>
    public bool? UseBatchNormInHead { get; set; }

    /// <summary>Gets or sets whether the length of the last layer's weights is learned. Default: false.</summary>
    public bool? LearnPrototypeLength { get; set; }

    /// <summary>Gets or sets the number of epochs at the start in which the head's last layer does not change. Default: 1.</summary>
    public int? FreezeLastLayerEpochs { get; set; }

    /// <summary>Gets the settings that were set, as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        if (StudentTemperature.HasValue) config["studentTemperature"] = StudentTemperature.Value;
        if (TeacherTemperatureStart.HasValue) config["teacherTemperatureStart"] = TeacherTemperatureStart.Value;
        if (TeacherTemperatureEnd.HasValue) config["teacherTemperatureEnd"] = TeacherTemperatureEnd.Value;
        if (TeacherTemperatureWarmupEpochs.HasValue) config["teacherTemperatureWarmupEpochs"] = TeacherTemperatureWarmupEpochs.Value;
        if (CenterMomentum.HasValue) config["centerMomentum"] = CenterMomentum.Value;
        if (BaseMomentum.HasValue) config["baseMomentum"] = BaseMomentum.Value;
        if (FinalMomentum.HasValue) config["finalMomentum"] = FinalMomentum.Value;
        if (NumLocalCrops.HasValue) config["numLocalCrops"] = NumLocalCrops.Value;
        if (LocalCropSize.HasValue) config["localCropSize"] = LocalCropSize.Value;
        if (BottleneckDimension.HasValue) config["bottleneckDimension"] = BottleneckDimension.Value;
        if (UseBatchNormInHead.HasValue) config["useBatchNormInHead"] = UseBatchNormInHead.Value;
        if (LearnPrototypeLength.HasValue) config["learnPrototypeLength"] = LearnPrototypeLength.Value;
        if (FreezeLastLayerEpochs.HasValue) config["freezeLastLayerEpochs"] = FreezeLastLayerEpochs.Value;
        return config;
    }

    /// <summary>Creates a copy of these settings.</summary>
    public DINOConfig Clone() => (DINOConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        SelfSupervisedLearningConfig<double>.RequirePositive(StudentTemperature, nameof(StudentTemperature));
        SelfSupervisedLearningConfig<double>.RequirePositive(TeacherTemperatureStart, nameof(TeacherTemperatureStart));
        SelfSupervisedLearningConfig<double>.RequirePositive(TeacherTemperatureEnd, nameof(TeacherTemperatureEnd));
        SelfSupervisedLearningConfig<double>.RequirePositive(LocalCropSize, nameof(LocalCropSize));
        SelfSupervisedLearningConfig<double>.RequirePositive(BottleneckDimension, nameof(BottleneckDimension));
        SelfSupervisedLearningConfig<double>.RequireNotNegative(TeacherTemperatureWarmupEpochs, nameof(TeacherTemperatureWarmupEpochs));
        SelfSupervisedLearningConfig<double>.RequireNotNegative(NumLocalCrops, nameof(NumLocalCrops));
        SelfSupervisedLearningConfig<double>.RequireNotNegative(FreezeLastLayerEpochs, nameof(FreezeLastLayerEpochs));
        if (CenterMomentum is { } givenCenterMomentum && !(givenCenterMomentum >= 0 && givenCenterMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(CenterMomentum), givenCenterMomentum, "The value must be from 0 to 1.");
        if (BaseMomentum is { } givenBaseMomentum && !(givenBaseMomentum >= 0 && givenBaseMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(BaseMomentum), givenBaseMomentum, "The value must be from 0 to 1.");
        if (FinalMomentum is { } givenFinalMomentum && !(givenFinalMomentum >= 0 && givenFinalMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(FinalMomentum), givenFinalMomentum, "The value must be from 0 to 1.");
    }
}
