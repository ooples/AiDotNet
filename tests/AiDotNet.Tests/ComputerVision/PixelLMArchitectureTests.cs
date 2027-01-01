using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// PixelLM (Ren et al., CVPR 2024) is MaverickRen/PixelLM's PixelLM-7B (#3064 stage 7): CLIP ViT-L/14 at 448, LLaVA-7B
/// with LoRA, a 2 x 3 token segmentation codebook and the multi-scale pixel decoder.
/// </summary>
public class PixelLMArchitectureTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 2);

    internal static PixelLMOptions Tiny(int classes = 2) => new()
    {
        NumClasses = classes, Seed = 5,
        ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 32, ClipLayers = 11, ClipHeads = 4, ClipIntermediate = 64,
        LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0,
        PromptDimension = 32, MaskDecoderDepth = 1, MaskDecoderMlpDimension = 64, MaskDecoderHeads = 2,
    };

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.29 * i + 0.1);
        return new Tensor<double>(values, shape);
    }

    [Fact]
    public void PaperConfiguration_MatchesTheReleasedPixelLM7B()
    {
        var c = PixelLM<double>.Configuration(new PixelLMOptions());
        // Counted from the released weights' modules (MaverickRen/PixelLM, PixelLM-7B):
        Assert.Equal(303_966_208L, PixelLMNetwork<double>.ClipParameterCount(c.Clip));          // CLIP ViT-L/14 at 448
        Assert.Equal(6_738_489_344L, PixelLMNetwork<double>.LlmParameterCount(c.Llm));          // LLaVA-7B, 32,009 tokens
        Assert.Equal(41_955_328L, PixelLMNetwork<double>.ProjectorParameterCount(c));           // mm_projector (and out_mm_projector)
        Assert.Equal(17_830_144L, PixelLMNetwork<double>.TextFcParameterCount(c));               // text_hidden_fcs
        // Neck 1,639,424 + no_mask_embed 256 + MaskDecoderMultiScale 7,571,940; the prompt encoder's point, box and
        // mask embeddings (5,964) are never used by PixelLM and are not built.
        Assert.Equal(1_639_424L + 256 + 7_571_940L, PixelLMNetwork<double>.PixelDecoderParameterCount(c));
        // LoRA r 8 on q_proj and v_proj of 32 layers.
        Assert.Equal(32L * 2 * (4096 * 8 + 8 * 4096), PixelLMNetwork<double>.LoraParameterCount(c.Llm));
    }

    [Fact]
    public void TinyConfiguration_ParameterCountFollowsTheFormula()
    {
        using var model = new PixelLM<double>(Architecture(28), new DeterministicTextEncoder<double>(), options: Tiny());
        Assert.Equal(PixelLMNetwork<double>.ParameterCount(PixelLM<double>.Configuration(Tiny())), (long)model.ParameterCount);
    }

    [Fact]
    public void Predict_ReturnsOneMaskPerClassName_AtTheInputResolution()
    {
        using var model = new PixelLM<double>(Architecture(40), new DeterministicTextEncoder<double>(), options: Tiny());
        var output = model.Predict(Pattern(1, 3, 40, 40));
        Assert.Equal(new[] { 1, 2, 40, 40 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));

        var a = model.SegmentFromExpression(Pattern(3, 40, 40), "the red car");
        Assert.Equal(new[] { 1, 40, 40 }, a.Masks.Shape.ToArray());
    }

    [Fact]
    public void Reload_UsesTheLiveTrainableTensorsAfterSelectionWasWarmed()
    {
        using var model = new PixelLM<double>(Architecture(28), new DeterministicTextEncoder<double>(), options: Tiny());
        var original = model.CollectModelTrainableTensors();
        Assert.NotEmpty(original);
        var roles = model.GetParameterStateChunks().Select(chunk => (chunk.StableId, chunk.Role)).ToArray();
        Assert.Contains(roles, slot => slot.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable);
        Assert.Contains(roles, slot => slot.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Frozen);
        var saved = model.Serialize();
        model.Deserialize(saved);

        Assert.Equal(roles, model.GetParameterStateChunks().Select(chunk => (chunk.StableId, chunk.Role)).ToArray());
        var selected = model.CollectModelTrainableTensors();
        var live = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.Network.TrainableLayers(), -1);
        Assert.Equal(original.Count, selected.Count);
        Assert.Equal(live.Count, selected.Count);
        var expected = new System.Collections.Generic.HashSet<Tensor<double>>(live,
            AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance);
        Assert.All(selected, tensor => Assert.True(expected.Remove(tensor)));
        Assert.Empty(expected);
    }

    [Fact]
    public void Train_UpdatesTheTrainableModules_AndLeavesTheFrozenTowerAlone()
    {
        using var model = new PixelLM<double>(Architecture(28), new DeterministicTextEncoder<double>(), options: Tiny());
        var image = Pattern(1, 3, 28, 28);
        var target = new Tensor<double>(new[] { 1, 2, 28, 28 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 28) % 28 < 14 ? 1 : 0;
        var before = model.Predict(image).ToArray();
        var clip = model.Network.Clip.PatchEmbedding.GetParameters().ToArray();
        model.Train(image, target);
        var after = model.Predict(image).ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.Equal(clip, model.Network.Clip.PatchEmbedding.GetParameters().ToArray());
    }
}
