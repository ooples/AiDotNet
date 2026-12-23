using AiDotNet.Document.GraphBased;
using AiDotNet.Document.OCR.TextDetection;
using AiDotNet.Document.Options;
using AiDotNet.Document.PixelToSequence;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NER.Options;
using AiDotNet.NER.SequenceLabeling;
using AiDotNet.NER.TransformerBased;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// A network and its optimizer both clip gradients and the smaller norm wins, so the official rule has to be set in both.
/// </summary>
public sealed class OfficialGradientClippingTests
{
    private static NeuralNetworkArchitecture<double> Page(int size) => new(InputType.ThreeDimensional,
        NeuralNetworkTaskType.MultiClassClassification, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 7);

    private static GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>> Settings(NeuralNetworkBase<double> model) =>
        Assert.IsAssignableFrom<GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            Assert.IsAssignableFrom<AiDotNet.Interfaces.IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>(model.TrainingOptimizer).GetOptions());

    [Fact]
    public void PickAndPseNet_DoNotClip()
    {
        // wenwenyu/PICK-pytorch trainer.py and config.json (Adam with AMSGrad); whai362/PSENet train.py.
        using var pick = new PICK<double>(Page(64));
        using var pseNet = new PSENet<double>(Page(64), options: new PSENetOptions { ImageSize = 64 });
        foreach (var model in new NeuralNetworkBase<double>[] { pick, pseNet })
        {
            Assert.Equal(0.0, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(model.TrainingOptimizer, model.EffectiveMaxGradNormValue));
            Assert.False(Settings(model).EnableGradientClipping);
        }
        Assert.True(Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(Settings(pick)).UseAMSGrad);
    }

    [Fact]
    public void Dessurt_ClipsEveryValueAtOne()
    {
        // herobd/dessurt trainer/qa_trainer.py: clip_grad_value_(parameters, 1).
        using var model = new Dessurt<double>(Page(32), new DessurtOptions
        {
            ImageSize = 32, MaxSequenceLength = 8, EncoderDim = 32, DecoderDim = 32, EncoderLayers = 1, DecoderLayers = 1, NumHeads = 2, VocabSize = 32,
        });
        var settings = Settings(model);
        Assert.Equal((true, GradientClippingMethod.ByValue, 1.0), (settings.EnableGradientClipping, settings.GradientClippingMethod, settings.MaxGradientValue));
        Assert.Equal(0.0, model.EffectiveMaxGradNormValue);
    }

    [Fact]
    public void WordCharBiLstmCrf_ClipsTheNormAtFive()
    {
        // Lample et al. 2016, Section 5.1.
        string[][] sentences = [["John", "sleeps"]];
        using var model = WordCharBiLSTMCRF<double>.Create(sentences, new BiLSTMCRFOptions(), maxWordLength: 8);
        Assert.Equal(5.0, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(model.TrainingOptimizer, model.EffectiveMaxGradNormValue));
        Assert.Equal(5.0, model.EffectiveMaxGradNormValue);
        Assert.Equal(5.0, Settings(model).MaxGradientNorm);
    }

    [Fact]
    public void BertTaggers_ClipAsTheirOfficialCode()
    {
        // google-research/bert and electra optimization.py, microsoft/DeBERTa optims/args.py: 1.
        // fairseq examples/roberta/config/finetuning: clip_norm 0.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 8, outputSize: 3);
        TransformerNEROptions Small(double? norm = null)
        {
            var options = new TransformerNEROptions
            {
                VocabularySize = 13, HiddenDimension = 8, NumAttentionHeads = 2, NumTransformerLayers = 1, IntermediateDimension = 12,
                MaxPositionEmbeddings = 9, MaxSequenceLength = 7, NumLabels = 3, LabelNames = ["O", "B-X", "I-X"],
            };
            if (norm is { } value) options.MaxGradNorm = value;
            return options;
        }

        using var bert = new BERTNER<double>(architecture, Small());
        using var electra = new ELECTRANER<double>(architecture, Small());
        using var deberta = new DeBERTaNER<double>(architecture, Small());
        using var roberta = new RoBERTaNER<double>(architecture, Small());
        using var xlmRoberta = new XLMRoBERTaNER<double>(architecture, Small());
        using var chosen = new RoBERTaNER<double>(architecture, Small(2.5));
        foreach (var (model, norm) in new (NeuralNetworkBase<double>, double)[]
            { (bert, 1.0), (electra, 1.0), (deberta, 1.0), (roberta, 0.0), (xlmRoberta, 0.0), (chosen, 2.5) })
        {
            Assert.Equal(norm, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(model.TrainingOptimizer, model.EffectiveMaxGradNormValue));
            Assert.Equal(norm > 0, Settings(model).EnableGradientClipping);
        }
    }
}
