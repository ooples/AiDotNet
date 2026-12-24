using System.IO;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>The checked values of <see cref="RcnnOptions"/>, with a preset's where the user left them unset.</summary>
internal sealed record RcnnSettings
{
    /// <summary>P2 to P5 and the subsampled P6.</summary>
    internal const int Levels = 5;

    private RcnnSettings()
    {
    }

    /// <summary>The project whose details without a setting of their own the model follows.</summary>
    internal RcnnPreset Preset { get; private init; } = RcnnPreset.Torchvision;

    /// <summary>Proposals per level before suppression while training.</summary>
    internal int TrainingCandidates { get; private init; } = 2000;

    internal int TrainingProposals { get; private init; } = 2000;
    internal int InferenceProposals { get; private init; } = 1000;
    internal double NmsThreshold { get; private init; } = 0.7;
    internal double[] AnchorSizes { get; private init; } = { 32, 64, 128, 256, 512 };
    internal double[] AspectRatios { get; private init; } = { 0.5, 1.0, 2.0 };
    internal double ProposalBeta { get; private init; } = 1.0 / 9;
    internal double BoxBeta { get; private init; } = 1.0 / 9;
    internal int SamplingRatio { get; private init; } = 2;
    internal bool AlignedPooling { get; private init; }
    internal bool DownsampleInFirstConvolution { get; private init; }
    internal bool BgrInput { get; private init; }
    internal bool TrainBackboneNormWeights { get; private init; }
    internal bool IgnoreAnchorsOutsideImage { get; private init; }

    private bool IsTorchvision => Preset == RcnnPreset.Torchvision;

    /// <summary>Whether anchors are rounded to whole pixels and spaced by the input size over the map size.</summary>
    internal bool TorchvisionAnchors => IsTorchvision;

    /// <summary>Whether an anchor or region that overlaps an object the most is given that object (<c>MaxIoUAssigner</c>).</summary>
    internal bool AssignsBestToItsObject => Preset == RcnnPreset.MMDetection;

    /// <summary>The lower bound of dw and dh; only MMDetection has one.</summary>
    internal double LowestDelta => Preset == RcnnPreset.MMDetection ? -RcnnBoxes.DeltaClamp : double.NegativeInfinity;

    /// <summary>Whether a proposal's sides must reach torchvision's minimum instead of being positive.</summary>
    internal double MinimumProposalSide => IsTorchvision ? 1e-3 : double.Epsilon;

    /// <inheritdoc cref="MinimumProposalSide"/>
    internal double MinimumDetectionSide => IsTorchvision ? 1e-2 : 0.0;

    /// <summary>Whether the box and mask branches have outputs for the background too, which nothing reads.</summary>
    internal bool PredictsBackgroundShapes => IsTorchvision;

    /// <summary>Whether mask targets are cut to 0 or 1, and masks pasted by sampling at the pixel centres.</summary>
    internal bool BinaryMasks => !IsTorchvision;

    /// <summary>The values a Faster or Mask R-CNN of the preset is published with (their base configurations).</summary>
    private static RcnnSettings Published(RcnnPreset preset) => preset switch
    {
        RcnnPreset.Torchvision => new RcnnSettings(),
        RcnnPreset.MMDetection => new RcnnSettings
        {
            Preset = preset, TrainingProposals = 1000, ProposalBeta = 0, BoxBeta = 0, SamplingRatio = 0, AlignedPooling = true,
            TrainBackboneNormWeights = true,
        },
        RcnnPreset.Detectron2 => new RcnnSettings
        {
            Preset = preset, TrainingProposals = 1000, ProposalBeta = 0, BoxBeta = 0, SamplingRatio = 0, AlignedPooling = true,
            DownsampleInFirstConvolution = true, BgrInput = true,
        },
        _ => throw new ArgumentOutOfRangeException(nameof(preset), preset, "Unknown R-CNN preset."),
    };

    /// <summary>Copies and checks the options of a model without cascade stages over its preset's values.</summary>
    internal static RcnnSettings Create(RcnnOptions? options)
    {
        var published = Published(options?.Preset ?? RcnnPreset.Torchvision);
        if (options is null) return published;
        if (options.ScaleStageGradients is not null)
            throw new NotSupportedException("ScaleStageGradients needs a model with cascade stages; leave it null.");
        var settings = published with
        {
            TrainingCandidates = options.TrainingProposals ?? published.TrainingCandidates,
            TrainingProposals = options.TrainingProposals ?? published.TrainingProposals,
            InferenceProposals = options.InferenceProposals ?? published.InferenceProposals,
            NmsThreshold = options.ProposalNmsThreshold ?? published.NmsThreshold,
            AnchorSizes = (options.AnchorSizes ?? published.AnchorSizes).ToArray(),
            AspectRatios = (options.AnchorAspectRatios ?? published.AspectRatios).ToArray(),
            BoxBeta = options.SmoothL1Beta ?? published.BoxBeta,
            ProposalBeta = options.ProposalSmoothL1Beta ?? options.SmoothL1Beta ?? published.ProposalBeta,
            SamplingRatio = options.RoiSamplingRatio ?? published.SamplingRatio,
            AlignedPooling = options.AlignedRoiPooling ?? published.AlignedPooling,
            DownsampleInFirstConvolution = options.DownsampleInFirstConvolution ?? published.DownsampleInFirstConvolution,
            BgrInput = options.BgrInput ?? published.BgrInput,
            TrainBackboneNormWeights = options.TrainBackboneNormWeights ?? published.TrainBackboneNormWeights,
            IgnoreAnchorsOutsideImage = options.IgnoreAnchorsOutsideImage ?? published.IgnoreAnchorsOutsideImage,
        };
        if (settings.TrainingProposals < 1)
            throw new ArgumentOutOfRangeException(nameof(options), settings.TrainingProposals, "TrainingProposals must be at least 1.");
        if (settings.InferenceProposals < 1)
            throw new ArgumentOutOfRangeException(nameof(options), settings.InferenceProposals, "InferenceProposals must be at least 1.");
        if (!(settings.NmsThreshold >= 0 && settings.NmsThreshold <= 1))
            throw new ArgumentOutOfRangeException(nameof(options), settings.NmsThreshold, "ProposalNmsThreshold must be between 0 and 1.");
        if (settings.AnchorSizes.Length != Levels || !settings.AnchorSizes.All(IsPositive))
            throw new ArgumentException($"AnchorSizes needs {Levels} positive values, one per pyramid level.", nameof(options));
        if (settings.AspectRatios.Length == 0 || !settings.AspectRatios.All(IsPositive))
            throw new ArgumentException("AnchorAspectRatios needs at least one value, and only positive ones.", nameof(options));
        foreach (double size in settings.AnchorSizes)
        {
            foreach (double ratio in settings.AspectRatios)
            {
                var (halfWidth, halfHeight) = RcnnBoxes.AnchorHalfExtents(size, ratio, settings.TorchvisionAnchors);
                if (!IsPositive(2 * halfWidth) || !IsPositive(2 * halfHeight))
                    throw new ArgumentException("Anchor sizes and ratios must produce finite, positive dimensions after rounding.", nameof(options));
            }
        }
        if (!IsBeta(settings.BoxBeta))
            throw new ArgumentOutOfRangeException(nameof(options), settings.BoxBeta, "SmoothL1Beta must be a finite number of at least 0.");
        if (!IsBeta(settings.ProposalBeta))
            throw new ArgumentOutOfRangeException(nameof(options), settings.ProposalBeta, "ProposalSmoothL1Beta must be a finite number of at least 0.");
        if (settings.SamplingRatio < 0)
            throw new ArgumentOutOfRangeException(nameof(options), settings.SamplingRatio, "RoiSamplingRatio must be at least 0.");
        return settings;
    }

    private static bool IsPositive(double value) => value > 0 && !double.IsInfinity(value);

    private static bool IsBeta(double value) => value >= 0 && !double.IsInfinity(value);

    /// <summary>The image size, normalization and thresholds the preset's models are published with.</summary>
    internal static DetectorDefaults Defaults(RcnnOptions? options) => options?.Preset switch
    {
        RcnnPreset.MMDetection => DetectorDefaults.MMDetectionRcnn,
        RcnnPreset.Detectron2 => DetectorDefaults.Detectron2Rcnn,
        _ => DetectorDefaults.TorchvisionRcnn,
    };

    /// <summary>The channels in the order the network reads them.</summary>
    internal Tensor<T> Channels<T>(Tensor<T> image) => BgrInput ? CvTensorOps<T>.Select(image, new[] { 2, 1, 0 }, 1) : image;

    /// <summary>The ResNet of the settings.</summary>
    internal ResNet<T> Backbone<T>(ResNetVariant variant, RcnnOptions? options)
    {
        if (options?.DownsampleInFirstConvolution is not null && variant < ResNetVariant.ResNet50)
            throw new NotSupportedException($"{variant} has no bottleneck blocks, so DownsampleInFirstConvolution must be null.");
        return new ResNet<T>(options: new ResNetBackboneOptions { Variant = variant, DownsampleInFirstConvolution = DownsampleInFirstConvolution });
    }

    /// <summary>The refusal of a weight file written under another preset, whose weights mean something else here.</summary>
    internal void RequirePreset(int stored)
    {
        if (stored != (int)Preset)
            throw new InvalidDataException($"The weight file was written with the preset {(RcnnPreset)stored} and this model has {Preset}; "
                + $"build the model with RcnnOptions.Preset = {(RcnnPreset)stored}.");
    }
}
