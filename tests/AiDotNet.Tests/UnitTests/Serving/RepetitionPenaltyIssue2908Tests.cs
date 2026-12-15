using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serving;

/// <summary>
/// Issue #2908: GenerationRequest.RepetitionPenalty was never read. The continuous batcher now applies the CTRL /
/// Hugging Face rule: a token already in the sequence has a positive logit divided by the penalty and a negative
/// logit multiplied by it.
/// </summary>
public class RepetitionPenaltyIssue2908Tests
{
    private const int Eos = 2;
    private const int Vocab = 10;

    private static Func<Tensor<float>, Tensor<float>> ConstantLogits(float rest, float five, float six) => input =>
    {
        int seq = input.Shape[^1];
        var values = new float[seq * Vocab];
        for (int p = 0; p < seq; p++)
            for (int i = 0; i < Vocab; i++)
                values[p * Vocab + i] = i == 5 ? five : i == 6 ? six : rest;
        return new Tensor<float>(values, new[] { 1, seq, Vocab });
    };

    private static async Task<List<int>> GreedyAsync(Func<Tensor<float>, Tensor<float>> model, float repetitionPenalty)
    {
        using var batcher = new ContinuousBatcher<float>(new ContinuousBatcherConfig
        {
            AutoStart = true,
            EosTokenId = Eos
        }, model);

        var result = await batcher.GenerateAsync(new GenerationRequest<float>
        {
            PromptTokenIds = new List<int> { 1 },
            MaxNewTokens = 4,
            Temperature = 0f,
            EosTokenId = Eos,
            RepetitionPenalty = repetitionPenalty
        });
        return result.GeneratedTokens.ToList();
    }

    [Fact(Timeout = 60000)]
    public async Task PositiveLogits_AreDividedByThePenalty()
    {
        // 5 -> 2.0, 6 -> 1.5. Once 5 has appeared its logit is 2.0 / 1.5 = 1.33 < 1.5, so 6 is chosen; once both have
        // appeared they are 1.33 and 1.0, so 5 wins again.
        var model = ConstantLogits(rest: 0f, five: 2.0f, six: 1.5f);

        Assert.Equal(new[] { 5, 5, 5, 5 }, await GreedyAsync(model, 1.0f));
        Assert.Equal(new[] { 5, 6, 5, 5 }, await GreedyAsync(model, 1.5f));
    }

    [Fact(Timeout = 60000)]
    public async Task NegativeLogits_AreMultipliedByThePenalty()
    {
        // 5 -> -0.5, 6 -> -0.6. A repeated 5 becomes -0.75 (dividing would raise it to -0.33 and keep repeating it).
        var model = ConstantLogits(rest: -10f, five: -0.5f, six: -0.6f);

        Assert.Equal(new[] { 5, 5, 5, 5 }, await GreedyAsync(model, 1.0f));
        Assert.Equal(new[] { 5, 6, 5, 5 }, await GreedyAsync(model, 1.5f));
    }
}
