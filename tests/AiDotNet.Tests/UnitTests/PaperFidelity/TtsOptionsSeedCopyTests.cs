using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.FlowDiffusion;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PaperFidelity;

public class TtsOptionsSeedCopyTests
{
    [Theory]
    [InlineData(null)]
    [InlineData(2294)]
    public void CopiesPreserveTheInheritedSeed(int? seed)
    {
        Assert.Equal(seed, new TtsModelOptions(new TtsModelOptions { Seed = seed }).Seed);
        Assert.Equal(seed, new DiTToTTSOptions(new DiTToTTSOptions { Seed = seed }).Seed);
    }

    [Fact]
    public void EveryOptionsCopyKeepsTheSeed()
    {
        var copied = 0;
        var lost = new List<string>();
        foreach (var type in typeof(ModelOptions).Assembly.GetTypes()
            .Where(type => type is { IsClass: true, IsAbstract: false, ContainsGenericParameters: false } && typeof(ModelOptions).IsAssignableFrom(type))
            .Where(type => type.GetConstructor(Type.EmptyTypes) is not null))
        {
            if (type.GetConstructor(new[] { type }) is not { } copyConstructor) continue;
            copied++;
            var source = Assert.IsAssignableFrom<ModelOptions>(Activator.CreateInstance(type));
            source.Seed = 2294;
            if (((ModelOptions)copyConstructor.Invoke(new object[] { source })).Seed != 2294) lost.Add(type.Name);
        }

        Assert.True(copied > 500, $"Only {copied} copy constructors were found.");
        Assert.True(lost.Count == 0, string.Join(", ", lost));
    }
}
