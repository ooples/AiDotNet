using System.Reflection;
using AiDotNet.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Pins which models opt out of fused compiled training, so a new opt-out has to be a decision
/// somebody made on purpose rather than a workaround that quietly accumulates.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why an inventory and not a rule.</b> <c>SupportsFusedCompiledTraining => false</c> is the
/// cheapest possible response to a model that misbehaves under compile-once replay, and it is almost
/// always the wrong one: this branch alone collected three such overrides — TableTransformer, PSENet
/// and BiaffineNER — whose justifications turned out to be one defect stated three ways ("live
/// aliases are not stable under compile-once replay"). Deleting them and fixing the cause is what
/// made the RG-LRU family fuse finitely with no opt-out at all.
/// </para>
/// <para>
/// A rule ("stateful layers must opt out") cannot express this: 53 of the 54 layers marked
/// <c>IsStateful</c> are fused-eligible today and are fine, because BatchNorm-style running state is
/// not the same problem as data-dependent control flow. So the honest guard is a census. The list
/// below is the set that existed when the flag was pruned back to master's condition; every entry is
/// a known-open item rather than an endorsement.
/// </para>
/// <para>
/// <b>If this test fails, do not just edit the list.</b> Growing it means a model was made to skip a
/// path instead of being fixed — the reviewer should ask for the underlying defect. Shrinking it is
/// the goal, and updating the list is then the correct and expected change.
/// </para>
/// </remarks>
public sealed class FusedCompiledTrainingOptOutInventoryTests
{
    /// <summary>
    /// The member the census counts. If it is ever renamed, this test starts reporting "no type
    /// declares this" and would pass vacuously, so the rename must come here too -- the removal
    /// assertion below is what makes that visible rather than silent.
    /// </summary>
    private const string PropertyName = "SupportsFusedCompiledTraining";

    /// <summary>
    /// The models that declared their own <c>SupportsFusedCompiledTraining => false</c> override at
    /// the time the per-layer flag was removed. Each is a candidate for the same treatment the
    /// RG-LRU family got: fix the replay defect, then delete the override.
    /// </summary>
    private static readonly string[] KnownOptOuts =
    {
        "DifferentiableNeuralComputer",
        "DistilBERTNER",
        "GLALanguageModel",
        "GatedDeltaNetLanguageModel",
        "Hippo",
        "NeuralTuringMachine",
        "RWKVForecaster",
        "SAM2",
        "VideoLLaMA2",

        // Kokoro reads its predicted durations back to the host and builds the token-to-frame alignment from them, so
        // the graph's shape and the alignment follow each step's data; a traced plan trained on a NaN loss with every
        // gradient zero.
        "Kokoro",

        // Video models whose step depends on values computed on the host from the step's own data, which a compiled
        // plan would bake at trace time and replay for every later step (the opt-out also covers their declared and
        // custom objectives, which would otherwise descend the first step's frozen draw):
        // - warps, splats and correlation lookups whose sampling grids, indices or validity masks come from each
        //   step's flow;
        "ABME", "AMT", "BiMVFI", "EMAVFI", "FloRNN", "IFRNet", "InterpAnyClearer", "M2M", "SoftSplat", "VFIformer",
        "XVFI",
        // - the release objectives FLAVR and VFIT train on, which draw their batch per step;
        "FLAVR", "VFIT",
        // - spectral normalization's power iteration, and RealBasicVSR's cleaning passes that stop on a host read
        //   of the residue;
        "DAMVSR", "DualXVSR", "RealBasicVSR", "RealBasicVSRSharp", "RealESRGANVideo", "RealViformer",
        // - diffusion and flow-matching steps that draw their timesteps, sigmas, noise and rollouts per step;
        "FlashVSR", "MGLDVSR", "RealisVSR", "SeedVR", "StreamDiffVSR",
        // - an agent whose choice reads host-side quality scores:
        "Upscale4KAgent",

        // - physics-informed and geometric-mechanics models whose training step differentiates the network once or
        //   twice with respect to its inputs via a nested backward pass (PinnAutodiff / createGraph), which a
        //   compile-once forward-backward plan cannot replay:
        "DeepRitzMethod", "HamiltonianNeuralNetwork", "LagrangianNeuralNetwork", "PhysicsInformedNeuralNetwork",
        "VariationalPINN",

        // - point-cloud transformers whose space-filling-curve serialization and octree pooling indices are
        //   data-dependent per point cloud:
        "Concerto", "PointTransformerV3", "Sonata",

        // - SAM-family and promptable/interactive segmentation models whose training objective samples prompts
        //   and corrective points on the host from each step's own predictions:
        "BiomedParse", "EdgeSAM", "EfficientSAM", "FastSAM", "MedSAM", "MobileSAM", "OpenVocabSAM", "SAM", "SEEM",
        "SlimSAM",

        // - YOLO-Seg instance segmenters whose loss assigns targets on the host from each step's predictions:
        "YOLO11Seg", "YOLO26Seg", "YOLOv12Seg", "YOLOv8Seg", "YOLOv9Seg",

        // - real-time and open-vocabulary segmenters whose OHEM/boundary/text-query selection reads host values
        //   per step:
        "CATSeg", "MaskAdapter", "PIDNet", "SAN", "SED",

        // - signature-informed portfolio transformer whose path signatures and attention biases are computed on
        //   the host per price window:
        "SignatureInformedTransformer",
    };

    [Fact]
    public void FusedCompiledTrainingOptOuts_MatchTheReviewedInventory()
    {
        var assembly = typeof(NeuralNetworkBase<double>).Assembly;

        var declaringTypes = assembly
            .GetTypes()
            .Where(type => type.GetProperty(
                    PropertyName,
                    BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public
                        | BindingFlags.DeclaredOnly) is not null)
            .Select(type => type.Name)
            // Generic model types arrive as "SAM2`1"; compare on the readable name.
            .Select(name => name.Contains('`') ? name[..name.IndexOf('`')] : name)
            .Distinct(StringComparer.Ordinal)
            // The base class declares the virtual itself; only overrides are interesting.
            .Where(name => !string.Equals(name, "NeuralNetworkBase", StringComparison.Ordinal))
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToArray();

        var expected = KnownOptOuts.OrderBy(name => name, StringComparer.Ordinal).ToArray();

        var added = declaringTypes.Except(expected, StringComparer.Ordinal).ToArray();
        var removed = expected.Except(declaringTypes, StringComparer.Ordinal).ToArray();

        Assert.True(
            added.Length == 0,
            "These models newly opt out of fused compiled training: " + string.Join(", ", added)
            + ". An opt-out skips the optimized path for every caller of that model rather than "
            + "fixing what breaks under compile-once replay, and this branch already deleted three "
            + "overrides that were one defect described three ways. Fix the replay defect, or add "
            + "the model here with the reason if it is genuinely unfixable.");

        Assert.True(
            removed.Length == 0,
            "These models no longer opt out: " + string.Join(", ", removed)
            + ". That is the goal — remove them from KnownOptOuts to record the progress.");
    }
}
