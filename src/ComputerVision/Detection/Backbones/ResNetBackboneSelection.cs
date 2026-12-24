using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// Picks the ResNet a detector builds from its options' <see cref="BackboneType"/>.
/// </summary>
/// <remarks>
/// <para>
/// DBNet's options name a backbone that is not a ResNet by default, which selects the paper's ResNet-50; the object
/// detectors' options name none by default and are refused when they name something else. DBNet's paper reports DB-ResNet-18 alongside DB-ResNet-50, DETR's reports
/// ResNet-101, and a smaller trunk is what bounds these models at test scale.
/// </para>
/// <para><b>For Beginners:</b> The backbone is the part of a detector that turns an image into
/// features. This lets you choose a smaller or larger ResNet; if you name something that is not a
/// ResNet, the model keeps the one its paper used.</para>
/// </remarks>
public static class ResNetBackboneSelection
{
    /// <summary>The ResNet variant <paramref name="backbone"/> names, or <paramref name="paperDefault"/>.</summary>
    /// <param name="backbone">The options' backbone choice.</param>
    /// <param name="paperDefault">The variant the model's paper uses when no ResNet is named.</param>
    public static ResNetVariant Resolve(BackboneType backbone, ResNetVariant paperDefault = ResNetVariant.ResNet50)
        => backbone switch
        {
            BackboneType.ResNet18 => ResNetVariant.ResNet18,
            BackboneType.ResNet34 => ResNetVariant.ResNet34,
            BackboneType.ResNet50 => ResNetVariant.ResNet50,
            BackboneType.ResNet101 => ResNetVariant.ResNet101,
            _ => paperDefault,
        };

    /// <summary>The depth a model size stands for: 18, 34, 50 (Medium, the published detectors' depth), 101 and 152 layers.</summary>
    internal static ResNetVariant ForSize(ModelSize size) => size switch
    {
        ModelSize.Nano => ResNetVariant.ResNet18,
        ModelSize.Small => ResNetVariant.ResNet34,
        ModelSize.Medium => ResNetVariant.ResNet50,
        ModelSize.Large => ResNetVariant.ResNet101,
        ModelSize.XLarge => ResNetVariant.ResNet152,
        _ => throw new ArgumentOutOfRangeException(nameof(size), size, "No ResNet depth is defined for this size."),
    };

    /// <summary>The ResNet an object detector's options name, or the paper's when they name none.</summary>
    /// <exception cref="ArgumentException">The backbone named is not a ResNet.</exception>
    internal static ResNetVariant ResolveOptional(BackboneType? backbone, string model, ResNetVariant paperDefault = ResNetVariant.ResNet50)
        => backbone switch
        {
            null => paperDefault,
            BackboneType.ResNet18 or BackboneType.ResNet34 or BackboneType.ResNet50 or BackboneType.ResNet101 => Resolve(backbone.Value, paperDefault),
            _ => throw new ArgumentException($"{model} is built on a ResNet and cannot use {backbone}.", nameof(backbone)),
        };
}
