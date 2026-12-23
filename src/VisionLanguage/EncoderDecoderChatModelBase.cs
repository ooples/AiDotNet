using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// The base of models that talk about what they see through an encoder-decoder language model such as Flan-T5: the encoder reads the
/// features and the question together, and the decoder writes the answer.
/// </summary>
/// <remarks><b>For Beginners:</b> It is used like <see cref="VisualChatModelBase{T}"/>. The only difference is inside: one half of the
/// language model reads, the other writes.</remarks>
/// <typeparam name="T">The numeric type.</typeparam>
public abstract partial class EncoderDecoderChatModelBase<T> : VisualChatModelBase<T>
{
    /// <summary>Creates the base.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="maxGradNorm">The gradient-norm limit; 0 for none.</param>
    protected EncoderDecoderChatModelBase(NeuralNetworkArchitecture<T> architecture, double maxGradNorm = 1.0)
        : base(architecture, maxGradNorm: maxGradNorm)
    {
    }

    /// <summary>The language model.</summary>
    private protected abstract T5Seq2Seq<T> TextModel { get; }

    /// <summary>The random numbers of the language model's dropout.</summary>
    private protected abstract Random DropoutRandom { get; }

    /// <summary>The most tokens of an answer that training reads, its end token included.</summary>
    private protected virtual int MaxTrainingAnswerTokens => int.MaxValue;

    private protected override LlamaNetwork<T> Decoder =>
        throw new NotSupportedException("This model's language model is an encoder-decoder, without the single decoder other chat models have.");

    private protected override bool HasDecoder => false;
    private protected override int Vocabulary => TextModel.Configuration.VocabularySize;
    private protected override int LanguageWidth => TextModel.Configuration.ModelDim;

    // T5's positions are relative, so its texts have no longest length.
    private protected override int ContextLength => int.MaxValue;
    private protected override int RoomAfter(VisualPrompt<T> prompt) => int.MaxValue;

    private protected override IReadOnlyCollection<int> EndTokenIds => new[] { TextModel.Configuration.EndTokenId };

    // The rules see what the decoder read, which begins with its start token.
    private protected override IReadOnlyList<int> WrittenBefore(VisualPrompt<T> prompt) => new[] { TextModel.Configuration.DecoderStartTokenId };

    private protected override IDecodingState StartWriting(VisualPrompt<T> prompt, bool keepHidden) => keepHidden
        ? throw new NotSupportedException("An encoder-decoder language model keeps no hidden states.")
        : new T5DecodingState<T>(TextModel, Engine, Read(prompt));

    private Tensor<T> Read(VisualPrompt<T> prompt)
    {
        var model = TextModel;
        var table = model.EncoderEmbedding ?? model.Shared;
        var embeddings = prompt.Embed(ids => Engine.Reshape(table.Forward(TtsIdTensors.From<T>(ids)), new[] { 1, ids.Count, LanguageWidth }), Engine);
        return model.EncodeEmbeddings(Engine.Reshape(embeddings, new[] { embeddings.Shape[1], LanguageWidth }), IsTrainingMode, DropoutRandom);
    }

    private protected override Tensor<T> AnswerScores(VisualPrompt<T> prompt, IReadOnlyList<int> answer)
    {
        var model = TextModel;
        var read = TtsIdTensors.From<T>(answer.Take(answer.Count - 1).Prepend(model.Configuration.DecoderStartTokenId).ToArray());
        return model.Decode(read, Read(prompt), IsTrainingMode, DropoutRandom);
    }

    // Each answer is written after all that was said before it, and every answer token counts the same.
    private protected override (Tensor<T> Loss, int Tokens) AnswerLoss(IReadOnlyList<VisualChatTurn<T>> turns)
    {
        var losses = new List<(Tensor<T> Loss, int Tokens)>();
        for (int i = 1; i < turns.Count; i += 2)
        {
            var prompt = new VisualPrompt<T>(Tokenizer, LanguageWidth);
            WriteTrainingPrompt(prompt, turns.Take(i).ToList());
            var answer = Tokenizer.Encode(turns[i].Text, new EncodingOptions { AddSpecialTokens = false }).TokenIds
                .Take(MaxTrainingAnswerTokens - 1).Append(TextModel.Configuration.EndTokenId).ToArray();
            losses.Add((TokenCrossEntropy(AnswerScores(prompt, answer), answer), answer.Length));
        }
        int tokens = losses.Sum(loss => loss.Tokens);
        return (losses.Select(loss => losses.Count == 1 ? loss.Loss : Engine.TensorMultiplyScalar(loss.Loss, NumOps.FromDouble((double)loss.Tokens / tokens)))
            .Aggregate(Engine.TensorAdd), tokens);
    }
}
