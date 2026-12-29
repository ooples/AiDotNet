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
            await fixture.ModelTrainedByTheBuilder_AnswersLikeTheOriginal();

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
