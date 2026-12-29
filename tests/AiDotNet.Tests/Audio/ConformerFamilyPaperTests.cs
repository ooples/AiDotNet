using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Data.Audio;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.SpeechRecognition.ConformerFamily;
using AiDotNet.SpeechRecognition.CTCVariants;
using AiDotNet.SpeechRecognition.NeMo;
using AiDotNet.SpeechRecognition.Multilingual;
using AiDotNet.SpeechRecognition.Robust;
using AiDotNet.SpeechRecognition.Streaming;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Gulati et al. 2020's Conformer recognizers: Table 1's sizes, the 4x convolution subsampling, and training with the CTC
/// and RNN-T objectives (#2397).
/// </summary>
public class ConformerFamilyPaperTests
{
    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.SequenceToSequence, inputSize: 8000, outputSize: 8);

    private static Tensor<double> Voice(int samples, double pitch)
    {
        var audio = new Tensor<double>(new[] { samples });
        for (int i = 0; i < samples; i++)
        {
            double t = i / 16000.0;
            audio[i] = 0.3 * Math.Sin(2 * Math.PI * pitch * t) + 0.15 * Math.Sin(2 * Math.PI * 3 * pitch * t) * Math.Sin(2 * Math.PI * 4 * t);
        }
        return audio;
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreTableOnesSizes()
    {
        await Task.Yield();
        // Table 1: Conformer (M) is 16 blocks, width 256, 4 heads, kernel 32, with a 640-unit LSTM; (L) is 17, 512, 8.
        var m = new ConformerOptions();
        Assert.Equal((16, 256, 4, 32, 640, 1), (m.NumEncoderLayers, m.EncoderDim, m.NumAttentionHeads, m.ConvKernel, m.PredictionDim, m.PredictionLayers));
        var l = new ConformerTransducerOptions();
        Assert.Equal((17, 512, 8, 32), (l.NumEncoderLayers, l.EncoderDim, l.NumAttentionHeads, l.ConvKernel));
        // Section 3.1: SpecAugment with 2 frequency masks (F = 27) and 10 time masks (pS = 0.05).
        Assert.Equal((2, 27, 10, 0.05), (m.FrequencyMasks, m.FrequencyMaskWidth, m.TimeMasks, m.TimeMaskRatio));
        Assert.Equal(80, m.NumMels);
    }

    private static ConformerCTCOptions TinyCtc() => new()
    {
        EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, VocabSize = 8,
        FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5,
    };

    [Fact(Timeout = 120000)]
    public async Task Subsampling_ReducesTheFrameRateFourTimes()
    {
        await Task.Yield();
        using var model = new ConformerCTC<double>(Architecture(), TinyCtc());
        // 0.5 s is 51 10 ms frames; two stride-2 3x3 convolutions give 12 frames of 40 ms.
        Assert.Equal(new[] { 12, 8 }, model.Predict(Voice(8000, 180)).Shape.ToArray());
    }

    [Fact(Timeout = 300000)]
    public async Task CtcTraining_LowersTheCtcLoss()
    {
        await Task.Yield();
        using var model = new ConformerCTC<double>(Architecture(), TinyCtc());
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var audio = Voice(8000, 180);
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        double Loss()
        {
            var logits = network.CtcLogits(network.Encode(network.Features(audio.ToArray()), training: false));
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            return engine.TensorCTCLoss(engine.Reshape(engine.TensorLogSoftmax(logits, axis: -1), new[] { logits.Shape[0], 1, 8 }),
                new Tensor<int>(labels, new[] { 3 }), new[] { logits.Shape[0] }, new[] { 3 }, 0)[0];
        }
        double before = Loss();
        for (int step = 0; step < 30; step++) model.Train(audio, target);
        double after = Loss();
        Assert.True(after < 0.5 * before, $"CTC loss {before} -> {after}");
    }

    [Fact(Timeout = 300000)]
    public async Task TransducerTraining_LowersTheTransducerLoss_AndGreedyDecodingRuns()
    {
        await Task.Yield();
        using var model = new ConformerTransducer<double>(Architecture(), new ConformerTransducerOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, PredictionDim = 16,
            JointDim = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5,
        });
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var audio = Voice(8000, 180);
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        double Loss() => network.TransducerLoss(network.Encode(network.Features(audio.ToArray()), training: false), labels)[0];
        double before = Loss();
        for (int step = 0; step < 30; step++) model.Train(audio, target);
        double after = Loss();
        Assert.True(after < 0.5 * before, $"transducer loss {before} -> {after}");
        _ = model.Transcribe(audio);
    }

    [Fact(Timeout = 120000)]
    public async Task StreamingConformer_AttendsWithinChunks()
    {
        await Task.Yield();
        Assert.Equal(10, new StreamingConformerOptions().AttentionChunkSize);
        Assert.Equal(10, new StreamingConformerOptions().ToConfiguration().AttentionChunkSize);
    }

    [Fact(Timeout = 60000)]
    public async Task BranchformerDefaults_AreTheLibriSpeechModels()
    {
        await Task.Yield();
        var b = new BranchformerOptions();
        Assert.Equal((18, 512, 8, 3072, 31), (b.NumEncoderLayers, b.EncoderDim, b.NumAttentionHeads, b.CgmlpDim, b.ConvKernel));
        // ESPnet LibriSpeech train_asr_e_branchformer: 17 blocks, width 512, 8 heads, 3072 cgMLP units, linear_units 1024.
        var e = new EBranchformerOptions();
        Assert.Equal((17, 512, 8, 3072, 1024, 31), (e.NumEncoderLayers, e.EncoderDim, e.NumAttentionHeads, e.CgmlpDim, e.EncoderDim * e.FeedForwardMultiplier, e.MergeKernel));
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task BranchformerTraining_LowersTheCtcLoss(bool enhanced)
    {
        await Task.Yield();
        var audio = Voice(8000, 180);
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        AiDotNet.NeuralNetworks.NeuralNetworkBase<double> model = enhanced
            ? new EBranchformer<double>(Architecture(), new EBranchformerOptions { EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, MergeKernel = 3, CgmlpDim = 32, NumMels = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5 })
            : new Branchformer<double>(Architecture(), new BranchformerOptions { EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, CgmlpDim = 32, NumMels = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5 });
        using (model)
        {
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            double Loss()
            {
                var logits = model.Predict(audio);
                return engine.TensorCTCLoss(engine.Reshape(engine.TensorLogSoftmax(logits, axis: -1), new[] { logits.Shape[0], 1, 8 }),
                    new Tensor<int>(labels, new[] { 3 }), new[] { logits.Shape[0] }, new[] { 3 }, 0)[0];
            }
            double before = Loss();
            for (int step = 0; step < 30; step++) model.Train(audio, target);
            double after = Loss();
            Assert.True(after < 0.5 * before, $"CTC loss {before} -> {after}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task FastConformer_SubsamplesEightTimes()
    {
        await Task.Yield();
        var o = new ParakeetCTCOptions();
        Assert.Equal((24, 1024, 8, 9, 256, o.Vocabulary.Length), (o.NumEncoderLayers, o.EncoderDim, o.NumAttentionHeads, o.ConvKernel, o.SubsamplingChannels, o.VocabSize));
        using var model = new ParakeetCTC<double>(Architecture(), new ParakeetCTCOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, SubsamplingChannels = 4,
            VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5,
        });
        // 51 10 ms frames through three stride-2 convolutions with padding 1: 26, 13, 7 frames of 80 ms.
        Assert.Equal(new[] { 7, 8 }, model.Predict(Voice(8000, 180)).Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task FastEmit_IsCausal_SoLaterAudioLeavesEarlierFramesUnchanged()
    {
        await Task.Yield();
        Assert.Equal((0.004, 16, 256), (new FastEmitOptions().FastEmitLambda, new FastEmitOptions().NumEncoderLayers, new FastEmitOptions().EncoderDim));
        using var model = new FastEmit<double>(Architecture(), new FastEmitOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, PredictionDim = 8, JointDim = 8,
            VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5,
        });
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var features = network.Features(Voice(8000, 180).ToArray());
        var changed = (double[,])features.Clone();
        for (int t = 40; t < changed.GetLength(0); t++)
            for (int b = 0; b < changed.GetLength(1); b++) changed[t, b] += 3.0;
        var a = network.Encode(features, training: false);
        var c = network.Encode(changed, training: false);
        // Feature frames 40 on reach encoder frames from (40 - 3) / 4 = 9 on through the subsampling's receptive field; the
        // causal blocks carry nothing back to frames 0 to 7.
        for (int t = 0; t < 8; t++)
            for (int k = 0; k < 16; k++) Assert.Equal(a[t, k], c[t, k], 10);
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task IntermediateCtc_TrainsAndMixesTheLosses(bool selfConditioned)
    {
        await Task.Yield();
        var interDefaults = new InterCTCOptions();
        Assert.Equal((12, 0.3), (interDefaults.NumEncoderLayers, interDefaults.IntermediateCtcWeight));
        Assert.Equal(new[] { 6 }, interDefaults.IntermediateCtcLayers);
        var selfDefaults = new SelfConditionedCTCOptions();
        Assert.Equal((18, 0.5), (selfDefaults.NumEncoderLayers, selfDefaults.IntermediateCtcWeight));
        Assert.Equal(new[] { 3, 6, 9, 12, 15 }, selfDefaults.IntermediateCtcLayers);
        var audio = Voice(8000, 180);
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        AiDotNet.NeuralNetworks.NeuralNetworkBase<double> model = selfConditioned
            ? new SelfConditionedCTC<double>(Architecture(), new SelfConditionedCTCOptions { EncoderDim = 16, NumEncoderLayers = 2, IntermediateCtcLayers = new[] { 1 }, NumAttentionHeads = 2, NumMels = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5 })
            : new InterCTC<double>(Architecture(), new InterCTCOptions { EncoderDim = 16, NumEncoderLayers = 2, IntermediateCtcLayers = new[] { 1 }, NumAttentionHeads = 2, NumMels = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5 });
        using (model)
        {
            var network = selfConditioned ? ((SelfConditionedCTC<double>)model).Network : ((InterCTC<double>)model).Network;
            if (network is null) throw new InvalidOperationException("native model");
            var features = network.Features(audio.ToArray());
            double Loss() => network.CtcTrainingLoss(features, labels, training: false)[0];
            var (output, intermediates) = network.EncodeWithIntermediates(features, training: false);
            double mixed = Loss(), final = network.CtcLoss(network.CtcLogits(output), labels)[0], inter = network.CtcLoss(intermediates[0], labels)[0];
            double w = selfConditioned ? 0.5 : 0.3;
            Assert.Equal((1 - w) * final + w * inter, mixed, 8);
            for (int step = 0; step < 30; step++) model.Train(audio, target);
            Assert.True(Loss() < 0.5 * mixed, $"mixed CTC loss {mixed} -> {Loss()}");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task HybridDefaults_AreTheReleasedRecipes()
    {
        await Task.Yield();
        // ESPnet LibriSpeech train_asr_conformer10_hop_length160: 12 x 512 Conformer, 8 heads, kernel 31, 6-layer decoder,
        // CTC weight 0.3, label smoothing 0.1. The published 5,000 BPE tokens come with a tokenizer; without one the size is that of the built-in list.
        var e = new ESPnetASROptions();
        Assert.Equal((12, 512, 8, 31, 6, 2048, 0.3, 0.1, e.Vocabulary.Length), (e.NumEncoderLayers, e.EncoderDim, e.NumAttentionHeads, e.ConvKernel, e.AttentionDecoderLayers, e.AttentionDecoderFeedForward, e.CtcWeight, e.LabelSmoothing, e.VocabSize));
        // OWSM v3.1 medium: 18 x 1024 E-Branchformer, 16 heads, 4096 cgMLP units, 18-layer decoder, 50,002 tokens, absolute positions.
        var o = new OWSMOptions();
        Assert.Equal((18, 1024, 16, 4096, 18, 4096, o.Vocabulary.Length, 0.0), (o.NumEncoderLayers, o.EncoderDim, o.NumAttentionHeads, o.CgmlpDim, o.AttentionDecoderLayers, o.AttentionDecoderFeedForward, o.VocabSize, o.RopeTheta));
        Assert.True(o.ToConfiguration().AbsolutePositions);
        // ESPnet LibriSpeech E-Branchformer: 1024 feed-forward units at width 512.
        Assert.Equal(1024, new EBranchformerOptions().EncoderDim * new EBranchformerOptions().FeedForwardMultiplier);
    }

    [Fact(Timeout = 300000)]
    public async Task HybridTraining_LowersTheJointLoss_AndAttentionDecodingRuns()
    {
        await Task.Yield();
        using var model = new ESPnetASR<double>(Architecture(), new ESPnetASROptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, AttentionDecoderLayers = 1,
            AttentionDecoderFeedForward = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, MaxTextLength = 6, Seed = 5,
        });
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var audio = Voice(8000, 180);
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        var features = network.Features(audio.ToArray());
        double Loss() => network.CtcTrainingLoss(features, labels, training: false)[0];
        var encoded = network.Encode(features, training: false);
        double ctc = network.CtcLoss(network.CtcLogits(encoded), labels)[0], attention = network.AttentionLoss(encoded, labels)[0];
        double before = Loss();
        Assert.Equal(0.3 * ctc + 0.7 * attention, before, 8);
        for (int step = 0; step < 30; step++) model.Train(audio, target);
        Assert.True(Loss() < 0.5 * before, $"joint loss {before} -> {Loss()}");
        Assert.True(model.Transcribe(audio).Text.Length <= 6);
    }

    [Fact(Timeout = 300000)]
    public async Task Moonshine_StemCompresses384x_AndTheDecoderTrains()
    {
        await Task.Yield();
        // Table 1: Tiny is width 288 with 6 + 6 layers, Base 416 with 8 + 8; both 8 heads; 32,768 tokens.
        var tiny = new AiDotNet.SpeechRecognition.Streaming.MoonshineOptions();
        var baseline = new AiDotNet.SpeechRecognition.Streaming.MoonshineBaseOptions();
        Assert.Equal((288, 6, 6, 8, tiny.Vocabulary.Length), (tiny.EncoderDim, tiny.NumEncoderLayers, tiny.NumDecoderLayers, tiny.NumAttentionHeads, tiny.VocabSize));
        Assert.Equal((416, 8, 8, 8), (baseline.EncoderDim, baseline.NumEncoderLayers, baseline.NumDecoderLayers, baseline.NumAttentionHeads));
        using var model = new AiDotNet.SpeechRecognition.Streaming.Moonshine<double>(Architecture(), new AiDotNet.SpeechRecognition.Streaming.MoonshineOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumDecoderLayers = 1, NumAttentionHeads = 2, VocabSize = 8, MaxTextLength = 5,
            MaxAudioLengthSeconds = 1, Seed = 5,
        });
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var audio = Voice(8000, 180);
        var features = network.Features(audio.ToArray());
        // 8000 samples: (8000 - 127) / 64 + 1 = 124, then 40, then 19 frames (about 384 samples each).
        Assert.Equal(19, network.Encode(features, training: false).Shape[0]);
        var labels = new[] { 3, 5, 4 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        double Loss() => network.CtcTrainingLoss(features, labels, training: false)[0];
        double before = Loss();
        for (int step = 0; step < 30; step++) model.Train(audio, target);
        Assert.True(Loss() < 0.5 * before, $"decoder loss {before} -> {Loss()}");
        Assert.Equal(new[] { 1, 8 }, model.Predict(audio).Shape.ToArray());
        _ = model.Transcribe(audio);
    }

    [Fact(Timeout = 60000)]
    public async Task PublishedConfigurations_AreTheDefaults()
    {
        await Task.Yield();
        // FireRedASR-AED-L (Table 1, section 2.1): width 1280, 16/16 layers, kernel 33, 7,832 tokens, tied decoder output.
        var f = new AiDotNet.SpeechRecognition.LLMIntegrated.FireRedASROptions();
        Assert.Equal((1280, 16, 16, 33, f.Vocabulary.Length, 80), (f.EncoderDim, f.NumEncoderLayers, f.NumDecoderLayers, f.ConvKernel, f.VocabSize, f.NumMels));
        Assert.True(f.ToConfiguration().DecoderTiedOutput);
        // Universal-1 (section 3.2): 24 x 1024 Conformer, 8 heads, 8-second chunks, absolute positions, 2,048 WordPieces.
        var a = new AiDotNet.SpeechRecognition.ProprietaryAPI.AssemblyAIUniversal2Options();
        Assert.Equal((24, 1024, 8, 200, 2048), (a.NumEncoderLayers, a.EncoderDim, a.NumAttentionHeads, a.AttentionChunkSize, a.VocabSize));
        Assert.True(a.ToConfiguration().AbsolutePositions);
        // Canary-1B (section 3): 24 + 24 layers at width 1024, kernel 9, 128 mels.
        var c = new NeMoMultitaskOptions();
        Assert.Equal((24, 24, 1024, 9, 128, c.Vocabulary.Length), (c.NumEncoderLayers, c.NumDecoderLayers, c.EncoderDim, c.ConvKernel, c.NumMels, c.VocabSize));
        Assert.Equal((32, 4), (new CanaryFlashOptions().NumEncoderLayers, new CanaryFlashOptions().NumDecoderLayers));
        // Mohamed et al. 2019, section 3.1: 10 + 10 blocks of width 1024, 16 heads, 2048 units, 512-dimensional decoder embedding.
        var t = new ConvTransformerOptions();
        Assert.Equal((10, 10, 1024, 16, 2048, 512), (t.NumEncoderLayers, t.NumDecoderLayers, t.EncoderDim, t.NumAttentionHeads, t.EncoderDim * t.FeedForwardMultiplier, t.DecoderEmbeddingDim));
    }

    [Fact(Timeout = 300000)]
    public async Task CtcSegmentation_AlignsLabelsInOrder_WithAConfidenceBelowZero()
    {
        await Task.Yield();
        using var model = new CTCSegmentation<double>(Architecture(), new CTCSegmentationOptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, NumMels = 16, AttentionDecoderLayers = 1, AttentionDecoderFeedForward = 16,
            VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, ConfidenceWindow = 4, Seed = 5,
        });
        var audio = Voice(8000, 180);
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        for (int step = 0; step < 20; step++) model.Train(audio, target);
        var (frames, confidence) = model.Segment(audio, labels);
        Assert.Equal(3, frames.Length);
        Assert.True(frames[0] < frames[1] && frames[1] < frames[2], string.Join(",", frames));
        Assert.True(confidence <= 0 && !double.IsNaN(confidence), $"confidence {confidence}");
    }

    [Fact(Timeout = 300000)]
    public async Task Emformer_SeesOnlyItsLookAhead_AndTrains()
    {
        await Task.Yield();
        var d = new EmformerRNNTOptions();
        // torchaudio emformer_rnnt_base: 20 layers, width 128 x 4, 8 heads, 2048 units, segments 16, look-ahead 4, left 30.
        Assert.Equal((20, 512, 8, 2048, 16, 4, 30, 1024), (d.NumEncoderLayers, d.TimeReductionInputDim * d.TimeReductionStride, d.NumAttentionHeads, d.FeedForwardDim, d.SegmentLength, d.RightContextLength, d.LeftContextLength, d.EncodingDim));
        using var model = new EmformerRNNT<double>(Architecture(), new EmformerRNNTOptions
        {
            NumMels = 16, TimeReductionInputDim = 4, NumEncoderLayers = 2, NumAttentionHeads = 2, FeedForwardDim = 16, SegmentLength = 8,
            RightContextLength = 4, LeftContextLength = 2, EncodingDim = 16, SymbolEmbeddingDim = 8, NumLstmLayers = 1, VocabSize = 8,
            FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5,
        });
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var features = network.Features(Voice(8000, 180).ToArray());
        var changed = (double[,])features.Clone();
        // Segments are 2 reduced frames (8 input frames) with 1 frame of look-ahead; changing input frames 24 on (reduced 6 on)
        // reaches segment 2 (reduced 4-5) through its look-ahead, but nothing reaches segments 0 and 1 (reduced 0-3).
        for (int t = 24; t < changed.GetLength(0); t++)
            for (int b = 0; b < changed.GetLength(1); b++) changed[t, b] += 2.0;
        var a = network.Encode(features, training: false);
        var c = network.Encode(changed, training: false);
        for (int t = 0; t < 4; t++)
            for (int k = 0; k < 16; k++) Assert.Equal(a[t, k], c[t, k], 10);
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        var audio = Voice(8000, 180);
        double Loss() => network.TransducerLoss(network.Encode(network.Features(audio.ToArray()), training: false), labels)[0];
        double before = Loss();
        for (int step = 0; step < 30; step++) model.Train(audio, target);
        Assert.True(Loss() < 0.5 * before, $"transducer loss {before} -> {Loss()}");
    }

    private static StreamingZipformerOptions TinyZipformer() => new()
    {
        NumMels = 16, NumLayersPerStack = new[] { 1, 1, 1 }, Downsampling = new[] { 1, 2, 1 }, FeedForwardDims = new[] { 16, 16, 16 },
        NumHeads = new[] { 2, 2, 2 }, EncoderDims = new[] { 8, 16, 12 }, ConvKernels = new[] { 3, 3, 3 }, QueryHeadDim = 4, ValueHeadDim = 2,
        PosHeadDim = 2, PosDim = 8, EmbedChannels = new[] { 2, 4, 4 }, DecoderDim = 8, JoinerDim = 8, ChunkSize = 0, VocabSize = 8,
        FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 1, Seed = 5,
    };

    [Fact(Timeout = 300000)]
    public async Task Zipformer_RunsItsFrameRates_AndTrains()
    {
        await Task.Yield();
        var d = new StreamingZipformerOptions();
        // icefall LibriSpeech: blocks 2,2,3,4,3,2; widths 192..512; downsampling 1,2,4,8,4,2; 500 tokens.
        Assert.Equal(new[] { 2, 2, 3, 4, 3, 2 }, d.NumLayersPerStack);
        Assert.Equal(new[] { 192, 256, 384, 512, 384, 256 }, d.EncoderDims);
        Assert.Equal(new[] { 1, 2, 4, 8, 4, 2 }, d.Downsampling);
        Assert.Equal((d.Vocabulary.Length, 512, 2), (d.VocabSize, d.DecoderDim, d.ContextSize));
        using var model = new StreamingZipformer<double>(Architecture(), TinyZipformer());
        var network = model.Network ?? throw new InvalidOperationException("native model");
        var audio = Voice(8000, 180);
        var encoded = network.Encode(network.Features(audio.ToArray()), training: false);
        // 51 frames: Conv-Embed (T - 7) / 2 = 22 frames at 50 Hz, then the output downsampling to 11 at 25 Hz; the output
        // width is the widest stack's (16), assembled from the last stack (12) and the wider middle one.
        Assert.Equal(new[] { 11, 16 }, encoded.Shape.ToArray());
        var labels = new[] { 3, 5, 2 };
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        double Loss() => network.TransducerLoss(network.Encode(network.Features(audio.ToArray()), training: false), labels)[0];
        double before = Loss();
        for (int step = 0; step < 30; step++) model.Train(audio, target);
        Assert.True(Loss() < 0.5 * before, $"transducer loss {before} -> {Loss()}");
    }

    private static InterCTC<double> TinyRecognizer() => new(Architecture(), new InterCTCOptions
    {
        EncoderDim = 16, NumEncoderLayers = 2, IntermediateCtcLayers = new[] { 1 }, NumAttentionHeads = 2, NumMels = 16,
        FrequencyMasks = 0, TimeMasks = 0, MaxAudioLengthSeconds = 2, Seed = 5,
    });

    [Fact(Timeout = 300000)]
    public async Task ARecognizer_TrainsThroughTheBuilder_OnAFolderOfRecordings()
    {
        await Task.Yield();
        string folder = Path.Combine(Path.GetTempPath(), "speech-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            void Save(string name, int samples, double pitch) => AiDotNet.Helpers.AudioHelper<double>.SaveWav(
                new Tensor<double>(Voice(samples, pitch).ToArray(), new[] { 1, 1, samples }), Path.Combine(folder, name), 16000);
            Save("one.wav", 12000, 180);
            Save("two.wav", 16000, 260);
            File.WriteAllLines(Path.Combine(folder, "metadata.csv"), new[] { "one|Hi, there!", "two|it is" });

            using var model = TinyRecognizer();
            var samples = new SpeechFolder<double>(model, folder);
            // "|" is the word space of the vocabulary; punctuation and capitals are not in it.
            string[] vocabulary = new InterCTCOptions().Vocabulary;
            Assert.Equal("hi|there", string.Concat(samples[0].Tokens.ToArray().Select(id => vocabulary[(int)id])));

            var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 30, Seed = 3 })
                .Build(samples);
            Assert.Same(model, result.Model);
            var losses = result.GetTrainingMetricsHistory()?["train_loss"] ?? new List<double>();
            Assert.Equal(30, losses.Count);
            Assert.True(losses[29] < 0.8 * losses[0], $"CTC loss {losses[0]} -> {losses[29]}");

            using var reopened = TinyRecognizer();
            reopened.Deserialize(model.Serialize());
            var wave = samples[0].Audio ?? throw new InvalidOperationException("no recording");
            Assert.Equal(model.Predict(wave).ToArray(), reopened.Predict(wave).ToArray());

            // A configured optimizer replaces the model's own: at a rate of zero nothing is learned.
            using var still = TinyRecognizer();
            still.Predict(wave);
            var before = still.GetParameters().ToArray();
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(still)
                .ConfigureOptimizer(new AiDotNet.Optimizers.GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new AiDotNet.Models.Options.GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0 }))
                .ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 2, Seed = 3 })
                .Build(samples);
            Assert.Equal(before, still.GetParameters().ToArray());

            // The same recording twice in a batch has the objective it has alone.
            var labels = samples[0].Tokens;
            var twice = new Tensor<double>(wave.ToArray().Concat(wave.ToArray()).ToArray(), new[] { 2, wave.Length });
            var twiceLabels = new Tensor<double>(labels.ToArray().Concat(labels.ToArray()).ToArray(), new[] { 2, labels.Length });
            var objective = (AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model;
            Assert.Equal(objective.EvaluateTrainingObjective(wave, labels), objective.EvaluateTrainingObjective(twice, twiceLabels), 8);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Theory]
    [InlineData("room 7", "'7'")]
    [InlineData("?!", "no letter")]
    public void ATextTheVocabularyCannotWrite_IsRefused(string text, string message)
    {
        using var model = TinyRecognizer();
        Assert.Contains(message, Assert.Throws<ArgumentException>(() => model.TranscriptLabels(text)).Message);
    }

    [Fact]
    public void ARecognizerOfCustomLayers_IsRefused()
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 34,
            layers: new List<AiDotNet.Interfaces.ILayer<double>> { new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(34) });
        using var model = new AiDotNet.SpeechRecognition.Robust.SpeechBrain<double>(architecture);
        var samples = new[] { new AiDotNet.TextToSpeech.TtsTrainingSample<double> { Tokens = new Tensor<double>(new[] { 1.0 }, new[] { 1 }), Audio = Voice(16, 180) } };
        Assert.Contains("does not train on", Assert.Throws<InvalidOperationException>(() =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).Build(samples)).Message);
    }

    [Fact]
    public void ARecognizerWithoutAVocabulary_IsRefused()
    {
        using var model = new ContextNet<double>(Architecture(), new ContextNetOptions { NumBlocks = 1 });
        Assert.Contains("no vocabulary", Assert.Throws<NotSupportedException>(() => new SpeechFolder<double>(model, Path.GetTempPath())).Message);
    }

    /// <summary>Gulati et al. 2020, section 3: a peak rate of 0.05/sqrt(d) after 10k steps, then the inverse square root.</summary>
    [Theory]
    [InlineData("Conformer", "EncoderDim")]
    [InlineData("ConformerFP", "HiddenDim")]
    [InlineData("ConformerCTC", "EncoderDim")]
    [InlineData("ConformerTransducer", "EncoderDim")]
    [InlineData("StreamingConformer", "EncoderDim")]
    [InlineData("AWSTranscribe", "EncoderDim")]
    public void LearningRate_PeaksAtTheRateOfThePaper(string name, string dimension)
    {
        var types = typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<>).Assembly.GetExportedTypes();
        var optionsType = types.Single(t => t.Name == name + "Options");
        object options = Activator.CreateInstance(optionsType) ?? throw new InvalidOperationException(name);
        var dimensionProperty = optionsType.GetProperty(dimension);
        Assert.NotNull(dimensionProperty);
        dimensionProperty.SetValue(options, 64);
        var constructor = types.Single(t => t.Name == name + "`1").MakeGenericType(typeof(double)).GetConstructors()
            .First(c => c.GetParameters().Any(p => p.ParameterType == optionsType) && c.GetParameters().All(p => p.ParameterType != typeof(string)));
        using var model = (AiDotNet.NeuralNetworks.NeuralNetworkBase<double>)constructor.Invoke(constructor.GetParameters().Select(p =>
            p.ParameterType == optionsType ? options
            : p.ParameterType == typeof(AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>)
                ? new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(inputFeatures: 80, outputSize: 34) : null).ToArray());

        var optimizer = Assert.IsAssignableFrom<AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(model.ResolveTrainingOptimizer());
        optimizer.BeginTrainingRun(steps: 100_000, epochs: 10);
        var settings = Assert.IsType<AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        Assert.Equal((0.9, 0.98, 1e-9), (settings.Beta1, settings.Beta2, settings.Epsilon));
        var schedule = Assert.IsType<AiDotNet.LearningRateSchedulers.NoamSchedule>(settings.LearningRateScheduler);
        Assert.Equal(10_000, schedule.WarmupSteps);
        double peak = 0.05 / Math.Sqrt(64);
        Assert.InRange(schedule.GetLearningRateAtStep(10_000), peak * 0.999, peak * 1.001);
        Assert.InRange(schedule.GetLearningRateAtStep(5_000), peak * 0.499, peak * 0.501);
        Assert.InRange(schedule.GetLearningRateAtStep(40_000), peak * 0.499, peak * 0.501);
    }
}
