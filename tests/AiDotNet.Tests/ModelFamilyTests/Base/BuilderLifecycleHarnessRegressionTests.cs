using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Tests.ModelFamilyTests.Generated;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Regression tests verifying that unbatched multi-channel segmentation fixtures (MedicalSAM2) and
/// sample-objective TTS fixtures (Vevo, EmotiVoice, MaskGCT, Pheme) execute end-to-end through
/// <see cref="AiModelBuilder{T, TInput, TOutput}"/> instead of recording <c>Builder NotMeasured</c>.
/// </summary>
public sealed class BuilderLifecycleHarnessRegressionTests
{
    private static readonly string[] RequiredBuilderProperties =
    {
        "Builder.Single.Train",
        "Builder.Single.TrainingChangesTheModel",
        "Builder.Single.Reload",
        "Builder.Single.SavingLeavesTheModelAlone",
        "Builder.Single.ResultClone",
        "Builder.Single.Copy",
        "Builder.Single.TrainAfterLoad",
    };

    [Fact]
    public void OneImageKeepsItsClassAxisWhenTheBuilderCreatesRows()
    {
        var classes = new[] { 1000 };
        var batched = new[] { 1, 1000 };
        Assert.Equal(new[] { 8, 3, 32, 32 }, NeuralNetworkModelTestBase<float>.LifecycleBatchShape(new[] { 3, 32, 32 }, true, 8));
        Assert.Equal(new[] { 8, 1000 }, NeuralNetworkModelTestBase<float>.LifecycleBatchShape(classes, true, 8));
        Assert.Equal(new[] { 8, 1000 }, NeuralNetworkModelTestBase<float>.LifecycleBatchShape(batched, false, 8));
        Assert.Equal(new[] { 1000 }, classes);
        Assert.Equal(new[] { 1, 1000 }, batched);
    }

    [Theory(Timeout = 300000)]
    [InlineData(typeof(MedicalSAM2Tests))]
    [InlineData(typeof(VevoTests))]
    [InlineData(typeof(EmotiVoiceTests))]
    [InlineData(typeof(MaskGCTTests))]
    [InlineData(typeof(PhemeTests))]
    public async Task BuilderLifecycle_ExecutesWithoutNotMeasured_AndMatchesAllSteps(Type fixtureType)
    {
        await Task.Yield();
        string tempDir = Path.Combine(Path.GetTempPath(), "aidotnet-builder-regression-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        string? previousDir = Environment.GetEnvironmentVariable(PaperFidelityResultLog.DirectoryVariable);
        try
        {
            Environment.SetEnvironmentVariable(PaperFidelityResultLog.DirectoryVariable, tempDir);
            object? instance = Activator.CreateInstance(fixtureType);
            var fixture = Assert.IsAssignableFrom<NeuralNetworkModelTestBase<float>>(instance);
            try
            {
                await fixture.InitializeAsync();
                await fixture.ModelTrainedByTheBuilder_AnswersLikeTheOriginal();
            }
            finally
            {
                await fixture.DisposeAsync();
            }

            var entries = new List<JObject>();
            foreach (string file in Directory.GetFiles(tempDir, "paper-fidelity-*.jsonl"))
            {
                foreach (string line in File.ReadLines(file))
                {
                    if (!string.IsNullOrWhiteSpace(line))
                        entries.Add(JObject.Parse(line));
                }
            }

            Assert.NotEmpty(entries);
            Assert.DoesNotContain(entries, entry =>
                string.Equals((string?)entry["property"], "Builder", StringComparison.Ordinal)
                && string.Equals((string?)entry["outcome"], "NotMeasured", StringComparison.Ordinal));

            foreach (string required in RequiredBuilderProperties)
            {
                Assert.Contains(entries, entry =>
                    string.Equals((string?)entry["property"], required, StringComparison.Ordinal)
                    && string.Equals((string?)entry["outcome"], "Matches", StringComparison.Ordinal));
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable(PaperFidelityResultLog.DirectoryVariable, previousDir);
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }
}
