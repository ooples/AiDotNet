using AiDotNet.Safety.Text;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Safety;

/// <summary>
/// Issue #3028 item 4: a claim that swaps the entity that carries the fact is not supported by the reference
/// (RefChecker / HHEM), while the same claim with the reference's entity stays grounded.
/// </summary>
public class GroundingEntitySwapTests
{
    private const string Doc = "The Eiffel Tower is located in Paris. It was completed in 1889. The tower is 330 meters tall. It was designed by the company of Gustave Eiffel.";

    [Fact]
    public void KnowledgeTriplet_FlagsSwappedObject_AndKeepsTheTrueOne()
    {
        var detector = new KnowledgeTripletHallucinationDetector<double>(new[] { Doc });
        Assert.NotEmpty(detector.EvaluateText("The Eiffel Tower is located in Rome."));
        Assert.Empty(detector.EvaluateText("The Eiffel Tower is located in Paris."));
    }

    [Fact]
    public void ReferenceBased_FlagsSwappedEntity_AndKeepsTheTrueOne()
    {
        var detector = new ReferenceBasedHallucinationDetector<double>(new[] { Doc });
        Assert.NotEmpty(detector.EvaluateText("The Eiffel Tower is located in Rome."));
        Assert.Empty(detector.EvaluateText("The Eiffel Tower is located in Paris."));
    }

    [Fact]
    public void ReferenceBased_FlagsSwappedYear()
    {
        var detector = new ReferenceBasedHallucinationDetector<double>(new[] { Doc });
        Assert.NotEmpty(detector.EvaluateText("It was completed in 1925."));
    }
}
