using System.Globalization;
using System.IO;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>
/// Reads the Faster and Mask R-CNN checkpoints of MMDetection and Detectron2 under torchvision's tensor names, which the layers'
/// loaders ask for.
/// </summary>
internal static class RcnnCheckpointNames
{
    /// <summary>Opens a published checkpoint of the preset's project and loads it.</summary>
    internal static void Load(string path, string model, RcnnPreset preset, Action<TorchTensorSource, double> load)
    {
        double epsilon = preset == RcnnPreset.Torchvision ? TorchvisionRcnnCheckpoint.BatchNormEpsilon(path) : TorchvisionRcnnCheckpoint.LayerEpsilon;
        // A name only this project gives its first convolution tells its checkpoints from the others'.
        DetectorCheckpoint.Load(path, $"{model} (preset {preset})", Map("backbone.body.conv1.weight", preset), source => load(source, epsilon),
            name => name.EndsWith(".num_batches_tracked", StringComparison.Ordinal) || name.Contains("cell_anchors")
                || name is "pixel_mean" or "pixel_std");
    }

    /// <summary>The checkpoint under torchvision's names.</summary>
    internal static TorchTensorSource AsTorchvision(TorchTensorSource source, RcnnPreset preset)
        => preset == RcnnPreset.Torchvision ? source : source.WithNames(name => Map(name, preset));

    /// <summary>The preset's name of a tensor torchvision calls <paramref name="name"/>, in its old or new spelling.</summary>
    internal static string Map(string name, RcnnPreset preset)
    {
        if (preset == RcnnPreset.Torchvision) return name;
        bool mmdetection = preset == RcnnPreset.MMDetection;
        int suffix = name.LastIndexOf('.');
        string layer = name.Substring(0, suffix), tensor = name.Substring(suffix);
        if (layer.EndsWith(".0.0", StringComparison.Ordinal) && layer.StartsWith("rpn.", StringComparison.Ordinal))
            layer = layer.Substring(0, layer.Length - 4);
        const string body = "backbone.body.";
        if (layer.StartsWith(body, StringComparison.Ordinal))
            return (mmdetection ? "backbone." + layer.Substring(body.Length) : Detectron2Backbone(layer.Substring(body.Length))) + tensor;

        var parts = layer.Split('.');
        if (layer.StartsWith("backbone.fpn.", StringComparison.Ordinal))
        {
            int level = Index(parts[3]);
            bool lateral = parts[2] == "inner_blocks";
            return (mmdetection
                ? $"neck.{(lateral ? "lateral_convs" : "fpn_convs")}.{level}.conv"
                : $"backbone.fpn_{(lateral ? "lateral" : "output")}{level + 2}") + tensor;
        }
        if (layer.StartsWith("roi_heads.mask_head.", StringComparison.Ordinal))
        {
            // mask_fcn1 to mask_fcn4 before torchvision 0.13, 0.0 to 3.0 since.
            const string old = "mask_fcn";
            int convolution = parts[2].StartsWith(old, StringComparison.Ordinal) ? Index(parts[2].Substring(old.Length)) - 1 : Index(parts[2]);
            return (mmdetection ? $"roi_head.mask_head.convs.{convolution}.conv" : $"roi_heads.mask_head.mask_fcn{convolution + 1}") + tensor;
        }
        return (layer switch
        {
            "rpn.head.conv" => mmdetection ? "rpn_head.rpn_conv" : "proposal_generator.rpn_head.conv",
            "rpn.head.cls_logits" => mmdetection ? "rpn_head.rpn_cls" : "proposal_generator.rpn_head.objectness_logits",
            "rpn.head.bbox_pred" => mmdetection ? "rpn_head.rpn_reg" : "proposal_generator.rpn_head.anchor_deltas",
            "roi_heads.box_head.fc6" => mmdetection ? "roi_head.bbox_head.shared_fcs.0" : "roi_heads.box_head.fc1",
            "roi_heads.box_head.fc7" => mmdetection ? "roi_head.bbox_head.shared_fcs.1" : "roi_heads.box_head.fc2",
            "roi_heads.box_predictor.cls_score" => mmdetection ? "roi_head.bbox_head.fc_cls" : layer,
            "roi_heads.box_predictor.bbox_pred" => mmdetection ? "roi_head.bbox_head.fc_reg" : layer,
            "roi_heads.mask_predictor.conv5_mask" => mmdetection ? "roi_head.mask_head.upsample" : "roi_heads.mask_head.deconv",
            "roi_heads.mask_predictor.mask_fcn_logits" => mmdetection ? "roi_head.mask_head.conv_logits" : "roi_heads.mask_head.predictor",
            _ => throw new ArgumentException($"torchvision's R-CNN models have no tensor '{name}'.", nameof(name)),
        }) + tensor;
    }

    private static string Detectron2Backbone(string layer)
    {
        const string root = "backbone.bottom_up.";
        if (layer == "conv1") return root + "stem.conv1";
        if (layer == "bn1") return root + "stem.conv1.norm";
        // layerN.block.(convK | bnK | downsample.0 | downsample.1)
        var parts = layer.Split('.');
        string part = parts[2] switch
        {
            "downsample" => parts[3] == "0" ? "shortcut" : "shortcut.norm",
            _ when parts[2].StartsWith("bn", StringComparison.Ordinal) => "conv" + parts[2].Substring(2) + ".norm",
            _ => parts[2],
        };
        return $"{root}res{Index(parts[0].Substring("layer".Length)) + 1}.{parts[1]}.{part}";
    }

    private static int Index(string digits) => int.Parse(digits, CultureInfo.InvariantCulture);
}
