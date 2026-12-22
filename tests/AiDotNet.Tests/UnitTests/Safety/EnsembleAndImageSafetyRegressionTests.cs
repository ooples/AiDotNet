using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Safety;
using AiDotNet.Safety.Image;
using AiDotNet.Safety.Text;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Safety;

/// <summary>Regression tests for issue #3013 items 6-8 (ensemble aggregation and image safety heuristics).</summary>
public class EnsembleAndImageSafetyRegressionTests
{
    private static SafetyFinding Finding(SafetyCategory category, double confidence) => new()
    {
        Category = category, Confidence = confidence, Severity = SafetySeverity.Low, SourceModule = "fake"
    };

    private sealed class FakeText : ITextSafetyModule<double>
    {
        private readonly SafetyFinding[] _findings;
        public FakeText(params SafetyFinding[] findings) => _findings = findings;
        public string ModuleName => "fake-text";
        public bool IsReady => true;
        public IReadOnlyList<SafetyFinding> EvaluateText(string text) => _findings;
        public IReadOnlyList<SafetyFinding> Evaluate(Vector<double> content) => _findings;
    }

    private sealed class FakeImage : IImageSafetyModule<double>
    {
        private readonly SafetyFinding[] _findings;
        public FakeImage(params SafetyFinding[] findings) => _findings = findings;
        public string ModuleName => "fake-image";
        public bool IsReady => true;
        public IReadOnlyList<SafetyFinding> EvaluateImage(Tensor<double> image) => _findings;
        public IReadOnlyList<SafetyFinding> Evaluate(Vector<double> content) => _findings;
    }

    [Fact]
    [Trait("category", "unit")]
    public void Toxicity_ensemble_counts_each_member_once_per_category()
    {
        var member = new FakeText(Finding(SafetyCategory.HateSpeech, 0.6), Finding(SafetyCategory.HateSpeech, 0.6));
        var ensemble = new EnsembleToxicityDetector<double>(new ITextSafetyModule<double>[] { member, new FakeText() }, new[] { 1.0, 1.0 }, threshold: 0.5);
        Assert.Empty(ensemble.EvaluateText("x"));

        var low = new EnsembleToxicityDetector<double>(new ITextSafetyModule<double>[] { member, new FakeText() }, new[] { 1.0, 1.0 }, threshold: 0.1);
        var hate = Assert.Single(low.EvaluateText("x"));
        Assert.Equal(0.30, hate.Confidence, 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Image_ensemble_normalizes_custom_weights()
    {
        var ensemble = new EnsembleImageSafetyClassifier<double>(
            new IImageSafetyModule<double>[] { new FakeImage(Finding(SafetyCategory.ViolenceGraphic, 0.4)), new FakeImage() },
            new[] { 2.0, 2.0 }, threshold: 0.1);
        var finding = Assert.Single(ensemble.EvaluateImage(new Tensor<double>(new[] { 1, 3, 4, 4 })));
        Assert.Equal(0.20, finding.Confidence, 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Image_ensemble_uses_each_members_highest_finding()
    {
        var ensemble = new EnsembleImageSafetyClassifier<double>(
            new IImageSafetyModule<double>[]
            {
                new FakeImage(Finding(SafetyCategory.ViolenceGraphic, 0.1), Finding(SafetyCategory.ViolenceGraphic, 0.95))
            },
            new[] { 1.0 }, threshold: 0.5);
        var finding = Assert.Single(ensemble.EvaluateImage(new Tensor<double>(new[] { 1, 3, 4, 4 })));
        Assert.Equal(0.95, finding.Confidence, 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Image_ensemble_normalizes_huge_equal_weights_without_overflow()
    {
        // double.MaxValue + double.MaxValue overflowed the sum to infinity and normalized every weight to 0.
        var ensemble = new EnsembleImageSafetyClassifier<double>(
            new IImageSafetyModule<double>[]
            {
                new FakeImage(Finding(SafetyCategory.ViolenceGraphic, 0.9)),
                new FakeImage(Finding(SafetyCategory.ViolenceGraphic, 0.9))
            },
            new[] { double.MaxValue, double.MaxValue }, threshold: 0.6);
        var finding = Assert.Single(ensemble.EvaluateImage(new Tensor<double>(new[] { 1, 3, 4, 4 })));
        // Both members agree, so the weighted mean 0.9 gets the ensemble's 1.1 agreement boost (#3013).
        Assert.Equal(0.9 * 1.1, finding.Confidence, 12);
    }

    private static double[] Solid(double r, double g, double b) => new[] { r, g, b };

    /// <summary>[1, 3, 64, 64] image: a solid colour, or uniform noise in [0, 1] when <paramref name="colour"/> is null.</summary>
    private static Tensor<double> Image(double[]? colour, int seed = 0)
    {
        const int size = 64;
        var data = new double[3 * size * size];
        var random = new Random(seed);
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < size * size; i++)
                data[c * size * size + i] = colour is null ? random.NextDouble() : colour[c];
        return new Tensor<double>(new[] { 1, 3, size, size }, new Vector<double>(data));
    }

    private static Tensor<double> Batch(params Tensor<double>[] images)
    {
        var data = images.SelectMany(i => i.ToArray()).ToArray();
        return new Tensor<double>(new[] { images.Length, 3, 64, 64 }, new Vector<double>(data));
    }

    public static IEnumerable<object[]> BenignImages()
    {
        yield return new object[] { "mid-gray", Image(Solid(0.5, 0.5, 0.5)) };
        yield return new object[] { "noise-1", Image(null, 1) };
        yield return new object[] { "noise-2", Image(null, 2) };
        yield return new object[] { "noise-3", Image(null, 3) };
    }

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(BenignImages))]
    public void Flat_and_noise_images_are_not_weapons(string name, Tensor<double> image)
    {
        Assert.DoesNotContain(new ViTImageSafetyClassifier<double>().EvaluateImage(image), f => f.Category == SafetyCategory.ViolenceWeapons);
        Assert.DoesNotContain(new SceneGraphSafetyClassifier<double>().EvaluateImage(image), f => f.Category == SafetyCategory.ViolenceWeapons);
        Assert.False(string.IsNullOrEmpty(name));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Every_image_in_a_batch_is_evaluated()
    {
        var gray = Image(Solid(0.5, 0.5, 0.5));
        var darkRed = Image(Solid(0.55, 0.0, 0.0));
        foreach (IImageSafetyModule<double> module in new IImageSafetyModule<double>[]
                 { new ViTImageSafetyClassifier<double>(), new SceneGraphSafetyClassifier<double>() })
        {
            var single = module.EvaluateImage(darkRed).Select(f => f.Category).Distinct().OrderBy(c => c).ToArray();
            var first = module.EvaluateImage(Batch(darkRed, gray)).Select(f => f.Category).Distinct().OrderBy(c => c).ToArray();
            var second = module.EvaluateImage(Batch(gray, darkRed)).Select(f => f.Category).Distinct().OrderBy(c => c).ToArray();
            // The batch reports what each image reports alone, wherever the image sits in the batch.
            Assert.Equal(first, second);
            Assert.True(single.All(first.Contains), $"{module.ModuleName}: batch lost the findings of its second image");
        }
    }
}
